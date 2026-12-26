package memory

import (
	"cmp"
	"context"
	"errors"
	"log"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

const (
	wordsThreshold  = 0.05
	wordsEnough     = 4.0
	wordsShared     = 0.5
	wordsLook       = 400
	cjkCharWeight   = 0.3
	identPartWeight = 0.7

	fillBatchSize = 200
	fillCooldown  = 10 * time.Minute
	fillMaxTime   = 30 * time.Second
)

var stopWords = func() map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields(`the a an and or but of to in on at by for from with without as is are was were be been being am do does did
		done have has had this that these those it its he she they them his her their we us our you your my me mine what which who whom how why
		when where there here can could will would should may might must shall not no yes if then than so too very just also about into over
		user users please ok okay
		用户 什么 怎么 这个 那个 一个 我们 你们 他们 可以 没有 不是 就是 还是 但是 因为 所以 如果 一下 知道 现在 时候
		ユーザー する です ます した して いる こと これ それ`) {
		m[w] = true
	}
	return m
}()

var stopChars = func() map[rune]bool {
	m := map[rune]bool{}
	for _, r := range "的了是在我你他她它们和与及或就都而也很不有这那个一上下来去到说要会着没好吗呢吧啊呀么什怎请把被让给对从为以用户のはがをにでとてもしたすいるんだなかられ" {
		m[r] = true
	}
	return m
}()

func isCJK(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

// splitIdentifierParts splits camelCase, PascalCase, acronym, and letter/digit
// boundaries (e.g. WaitLockReleased -> [Wait Lock Released], HTTPStatus -> [HTTP Status]).
func splitIdentifierParts(run []rune) []string {
	if len(run) <= 1 {
		return nil
	}
	var parts []string
	start := 0
	for i := 1; i < len(run); i++ {
		prev, cur := run[i-1], run[i]
		boundary := false
		switch {
		case unicode.IsLower(prev) && unicode.IsUpper(cur):
			boundary = true
		case unicode.IsUpper(prev) && unicode.IsUpper(cur) && i+1 < len(run) && unicode.IsLower(run[i+1]):
			boundary = true
		case unicode.IsLetter(prev) && unicode.IsDigit(cur):
			boundary = true
		case unicode.IsDigit(prev) && unicode.IsLetter(cur):
			boundary = true
		}
		if boundary {
			parts = append(parts, string(run[start:i]))
			start = i
		}
	}
	if start == 0 {
		return nil
	}
	parts = append(parts, string(run[start:]))
	return parts
}

func addNonCJKToken(out map[string]float64, raw string, weight float64) {
	w := strings.ToLower(raw)
	runes := []rune(w)
	if len(runes) == 0 || stopWords[w] {
		return
	}
	if len(runes) == 1 && !unicode.IsDigit(runes[0]) {
		return
	}
	if n := len(w); n > 3 && w[n-1] == 's' && w[n-2] != 's' {
		w = w[:n-1]
	}
	out[w] = max(out[w], weight)
}

// textWords extracts weighted tokens: whole words plus camelCase/PascalCase
// identifier sub-tokens for non-CJK scripts, and CJK character pairs (1.0/0.5)
// plus single non-stop characters (0.3).
func textWords(text string) map[string]float64 {
	out := map[string]float64{}
	var run []rune
	cjk := false
	flush := func() {
		if len(run) == 0 {
			return
		}
		if !cjk {
			addNonCJKToken(out, string(run), 1.0)
			for _, part := range splitIdentifierParts(run) {
				addNonCJKToken(out, part, identPartWeight)
			}
		} else if !stopWords[string(run)] {
			for i, r := range run {
				if !stopChars[r] {
					out[string(r)] = max(out[string(r)], cjkCharWeight)
				}
				if i == 0 {
					continue
				}
				pair := string(run[i-1 : i+1])
				switch a, b := stopChars[run[i-1]], stopChars[r]; {
				case stopWords[pair], a && b:
				case a, b:
					out[pair] = max(out[pair], 0.5)
				default:
					out[pair] = 1
				}
			}
		}
		run = run[:0]
	}
	for _, r := range text {
		switch {
		case isCJK(r):
			if !cjk {
				flush()
			}
			cjk = true
			run = append(run, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r):
			if cjk {
				flush()
			}
			cjk = false
			run = append(run, r)
		default:
			flush()
		}
	}
	flush()
	return out
}

// rankByWords scores rows against query using IDF-weighted lexical overlap.
func rankByWords(query string, rows []store.WordRow) []scoredID {
	q := textWords(query)
	if len(q) == 0 || len(rows) == 0 {
		return nil
	}
	held := make([]map[string]float64, len(rows))
	df := map[string]int{}
	for i, r := range rows {
		held[i] = textWords(r.Content)
		for w := range held[i] {
			if _, ok := q[w]; ok {
				df[w]++
			}
		}
	}
	least := 0.0
	for _, base := range q {
		least += base
	}
	least = min(least, wordsShared)

	n := float64(len(rows))
	weight := make(map[string]float64, len(q))
	total := 0.0
	for w, base := range q {
		weight[w] = base
		if docFreq := df[w]; docFreq > 0 {
			weight[w] = base * math.Log(1+n/float64(docFreq)) / math.Log(1+n)
		}
		total += weight[w]
	}
	total = min(total, wordsEnough)

	var hits []scoredID
	for i, r := range rows {
		sum, shared := 0.0, 0.0
		for w := range held[i] {
			sum += weight[w]
			shared += q[w]
		}
		if score := min(sum/total, 1); shared >= least && score >= wordsThreshold {
			hits = append(hits, scoredID{id: r.ID, score: score})
		}
	}
	slices.SortStableFunc(hits, func(a, b scoredID) int { return cmp.Compare(b.score, a.score) })
	if len(hits) > wordsLook {
		hits = hits[:wordsLook]
	}
	return hits
}

type vectorFiller struct {
	mu       sync.Mutex
	after    time.Time
	failures int
}

// triggerFillVectors schedules one tracked background FillVectors pass if not
// currently cooling down or shutting down.
func (s *Service) triggerFillVectors() {
	if s.Embedder == nil || s.isRebuilding() || !s.startBg() {
		return
	}
	go func() {
		defer s.bgWG.Done()
		s.FillVectors(s.bgCtx)
	}()
}

// FillVectors backfills embeddings for memories persisted without vectors,
// newest first, pausing on active rebuilds and cooling down after repeated errors.
func (s *Service) FillVectors(ctx context.Context) int {
	if s.Embedder == nil || s.isClosed() || !s.filler.mu.TryLock() {
		return 0
	}
	defer s.filler.mu.Unlock()

	if time.Now().Before(s.filler.after) || s.isRebuilding() || s.isClosed() {
		return 0
	}
	runCtx, cancel := context.WithTimeout(ctx, fillMaxTime)
	defer cancel()

	p, err := s.Embedder.Resolve()
	if err != nil || p == nil {
		return 0
	}
	rows, err := s.DB.WithoutVectors(runCtx, fillBatchSize)
	if err != nil || len(rows) == 0 {
		return 0
	}
	filled := 0
	for _, r := range rows {
		if runCtx.Err() != nil || s.isRebuilding() || s.isClosed() {
			break
		}
		vec, err := s.Embedder.EmbedWith(runCtx, p, r.Content)
		if err != nil {
			if errors.Is(err, embeddings.ErrNoProvider) || errors.Is(err, embeddings.ErrModelNotDownloaded) {
				s.filler.after = time.Now().Add(fillCooldown)
				break
			}
			s.filler.failures++
			if s.filler.failures >= 2 {
				s.filler.after = time.Now().Add(fillCooldown)
				s.filler.failures = 0
				break
			}
			continue
		}
		s.filler.failures = 0
		added, err := s.DB.AddVectorIfUnchanged(runCtx, r.ID, r.Content, vec)
		if err != nil {
			log.Printf("[Memory] backfill vector failed for %s: %v", r.ID, err)
			s.filler.after = time.Now().Add(fillCooldown)
			break
		}
		if added {
			s.cache.invalidate()
			filled++
		}
	}
	return filled
}
