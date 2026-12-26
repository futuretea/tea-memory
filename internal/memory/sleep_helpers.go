package memory

import (
	"encoding/json"
	"errors"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"golang.org/x/text/unicode/norm"

	"github.com/futuretea/tea-memory/internal/store"
)

const (
	sleepBackoffThreshold = 3
	sleepMaxClusterSize   = 50
	sleepYieldEvery       = 64
)

var (
	errSleepCancelled = errors.New("cancelled")
	dailyTimeRE       = regexp.MustCompile(`^(\d{1,2}):(\d{2})$`)
	whitespaceRunRE   = regexp.MustCompile(`\s+`)
)

type synthItem struct {
	Content    string
	Durability string
}

type simPair struct {
	i, j int
	a, b string
	sim  float64
}

type nearDuplicate struct {
	keep   store.Memory
	losers []store.Memory
}

func normalizeMemoryContent(s string) string {
	return strings.TrimSpace(whitespaceRunRE.ReplaceAllString(norm.NFC.String(s), " "))
}

func parseDailyTime(s string) (hour, minute int, ok bool) {
	m := dailyTimeRE.FindStringSubmatch(strings.TrimSpace(s))
	if m == nil {
		return 3, 0, false
	}
	h, _ := strconv.Atoi(m[1])
	min, _ := strconv.Atoi(m[2])
	if h > 23 || min > 59 {
		return 3, 0, false
	}
	return h, min, true
}

func localDateKey(t time.Time) string {
	return t.Local().Format("2006-01-02")
}

func dateKeyOfISO(iso string) string {
	t, ok := ParseTimestamp(iso)
	if !ok {
		return ""
	}
	return localDateKey(t)
}

func completedSleepOn(runs []store.SleepRun, day string) bool {
	for _, r := range runs {
		if r.Status == "completed" && dateKeyOfISO(r.StartedAt) == day {
			return true
		}
	}
	return false
}

func shouldSleepBackOff(runs []store.SleepRun, today string, threshold int) bool {
	n := 0
	for _, r := range runs {
		if r.Status != "failed" || dateKeyOfISO(r.StartedAt) != today {
			break
		}
		n++
		if n >= threshold {
			return true
		}
	}
	return false
}

func rankSleepScore(m store.Memory, namespaced bool) float64 {
	score := 0.0
	if m.Metadata.Durability != "temporary" {
		score = 1_000_000
	}
	if namespaced && m.UserID != "" {
		score += 100_000
	}
	score += m.Metadata.Importance * 1000
	score += math.Min(float64(m.Metadata.AccessCount), 10_000)
	if t, ok := ParseTimestamp(m.UpdatedAt); ok {
		score += float64(t.Unix()) / 1e9
	}
	return score
}

func sortMemoriesByRank(ms []store.Memory, namespaced bool) []store.Memory {
	out := append([]store.Memory(nil), ms...)
	sort.SliceStable(out, func(i, j int) bool {
		return rankSleepScore(out[i], namespaced) > rankSleepScore(out[j], namespaced)
	})
	return out
}

func buildSynthesisMetadata(sources []store.Memory, rep store.Memory, durability string) store.MemoryMetadata {
	tags := []string{"sleep-merged"}
	seenTag := map[string]bool{"sleep-merged": true}
	maxAccess := 0
	var anchors []store.OriginAnchor
	for _, m := range sources {
		for _, t := range m.Metadata.Tags {
			if t != "" && !seenTag[t] {
				seenTag[t] = true
				tags = append(tags, t)
			}
		}
		if m.Metadata.AccessCount > maxAccess {
			maxAccess = m.Metadata.AccessCount
		}
		anchors = append(anchors, m.Metadata.OriginAnchors...)
	}
	dur := durability
	if dur != "temporary" {
		dur = "permanent"
	}
	return store.MemoryMetadata{
		Source:        "auto",
		Durability:    dur,
		Tags:          tags,
		Importance:    rep.Metadata.Importance,
		AccessCount:   maxAccess,
		OriginAnchors: ValidateOriginAnchors(anchors),
	}
}

// parseMergeResponse parses Layer 3 LLM JSON strictly allowlisting delete IDs to cluster
// members and ignoring unrelated JSON objects that lack both "delete" and "synthesize".
func parseMergeResponse(raw string, cluster []store.Memory) (deleteIDs []string, synth []synthItem) {
	valid := make(map[string]bool, len(cluster))
	for _, m := range cluster {
		valid[m.ID] = true
	}
	for _, src := range append(extractFencedBlocks(raw), raw) {
		for _, span := range extractJSONSpans(src, '{', '}') {
			var obj struct {
				Delete     *[]string `json:"delete"`
				Synthesize *[]struct {
					Content    string `json:"content"`
					Durability string `json:"durability"`
				} `json:"synthesize"`
			}
			if err := json.Unmarshal([]byte(span), &obj); err != nil {
				continue
			}
			if obj.Delete == nil && obj.Synthesize == nil {
				continue
			}
			seenDel := map[string]bool{}
			if obj.Delete != nil {
				for _, id := range *obj.Delete {
					if valid[id] && !seenDel[id] {
						seenDel[id] = true
						deleteIDs = append(deleteIDs, id)
					}
				}
			}
			if obj.Synthesize != nil {
				for _, s := range *obj.Synthesize {
					c := strings.TrimSpace(s.Content)
					if c == "" {
						continue
					}
					d := "permanent"
					if s.Durability == "temporary" {
						d = "temporary"
					}
					synth = append(synth, synthItem{Content: c, Durability: d})
				}
			}
			return deleteIDs, synth
		}
	}
	return nil, nil
}
