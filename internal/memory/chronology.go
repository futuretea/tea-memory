package memory

import (
	"encoding/json"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/store"
)

// MemoryTimeRules governs temporal grounding during retrieval, extraction, dedup, and synthesis.
const MemoryTimeRules = `Preserve original message sent-at timestamps and known timezones. Resolve relative dates against the ORIGINAL message, never memory creation/access/update time or today's date. Store absolute event, planned deadline and actual completion dates separately in the memory content. For time-sensitive memories, also include the original source sent-at and timezone in the content so the anchor survives independent retrieval. A promise is not completion; importing an old record does not make its event recent. Preserve these distinctions through deduplication and synthesis. Unknown source dates/timezones must remain unknown; do not infer them from memory saved-at.`

var utcAliases = map[string]bool{
	"UTC": true, "Etc/UTC": true, "Etc/UCT": true, "UCT": true, "Etc/Universal": true, "Universal": true,
	"Etc/Zulu": true, "Zulu": true, "GMT": true, "Etc/GMT": true, "Etc/GMT0": true, "GMT0": true,
	"Etc/GMT+0": true, "Etc/GMT-0": true, "GMT+0": true, "GMT-0": true, "Etc/Greenwich": true, "Greenwich": true,
}

var zoneNameRE = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_+-]*(/[A-Za-z0-9_+-]+){0,2}$`)

// ValidateTimeZone returns a canonical IANA timezone name or "" if invalid.
func ValidateTimeZone(tz string) string {
	tz = strings.TrimSpace(tz)
	if tz == "" || len(tz) > 100 {
		return ""
	}
	if utcAliases[tz] {
		return "UTC"
	}
	if !zoneNameRE.MatchString(tz) || tz == "Local" {
		return ""
	}
	if _, err := time.LoadLocation(tz); err != nil {
		return ""
	}
	return tz
}

// ParseTimestamp parses RFC3339 / RFC3339Nano timestamps into UTC time.
func ParseTimestamp(s string) (time.Time, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return time.Time{}, false
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339, "2006-01-02T15:04:05.000Z"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UTC(), true
		}
	}
	return time.Time{}, false
}

// FormatISO formats a timestamp in canonical millisecond UTC ISO-8601 form.
func FormatISO(t time.Time) string {
	return t.UTC().Format("2006-01-02T15:04:05.000Z")
}

// ValidateOriginAnchors normalizes, validates, and deduplicates source message anchors.
func ValidateOriginAnchors(in []store.OriginAnchor) []store.OriginAnchor {
	if len(in) == 0 {
		return nil
	}
	out := make([]store.OriginAnchor, 0, len(in))
	seen := make(map[store.OriginAnchor]struct{}, len(in))
	for _, a := range in {
		id := strings.TrimSpace(a.MessageID)
		if id == "" {
			continue
		}
		t, ok := ParseTimestamp(a.SentAt)
		if !ok {
			continue
		}
		tz := ValidateTimeZone(a.TimeZone)
		if tz == "" {
			tz = "unknown"
		}
		norm := store.OriginAnchor{
			MessageID: id,
			SentAt:    FormatISO(t),
			TimeZone:  tz,
		}
		if _, dup := seen[norm]; dup {
			continue
		}
		seen[norm] = struct{}{}
		out = append(out, norm)
	}
	return out
}

// AnchorsFromMessages collects validated OriginAnchors from non-summary user messages.
func AnchorsFromMessages(msgs []TurnMessage) []store.OriginAnchor {
	var raw []store.OriginAnchor
	for _, m := range msgs {
		if m.Role != "user" || m.Summary {
			continue
		}
		raw = append(raw, store.OriginAnchor{
			MessageID: m.ID,
			SentAt:    m.SentAt,
			TimeZone:  m.TimeZone,
		})
	}
	return ValidateOriginAnchors(raw)
}

// FormatTemporalContext produces the prompt annotation separating saved-at time
// from original message chronology anchors.
func FormatTemporalContext(createdAt string, anchors []store.OriginAnchor) string {
	savedAt := "unknown"
	if t, ok := ParseTimestamp(createdAt); ok {
		savedAt = FormatISO(t)
	}
	valid := ValidateOriginAnchors(anchors)
	src := "original message time/timezone unknown"
	if len(valid) > 0 {
		b, _ := json.Marshal(valid)
		src = "source-message anchors: " + string(b)
	}
	return "[Memory saved-at: " + savedAt + "; " + src + "; saved-at is NOT event/due/completion time.]"
}

// TemporalDuplicateIdentity returns a deterministic key preventing exact-dedup from
// collapsing distinct time-anchored or unknown-source temporary memories.
func TemporalDuplicateIdentity(m store.Memory) string {
	valid := ValidateOriginAnchors(m.Metadata.OriginAnchors)
	if len(valid) > 0 {
		keys := make([]string, len(valid))
		for i, a := range valid {
			b, _ := json.Marshal(a)
			keys[i] = string(b)
		}
		sort.Strings(keys)
		b, _ := json.Marshal(keys)
		return string(b)
	}
	if m.Metadata.Durability == "temporary" {
		return "unknown-source:" + m.ID
	}
	return ""
}

// RequiresTemporalMediation reports whether a memory cluster contains temporary or
// origin-anchored entries that must be judged by LLM synthesis rather than blind merges.
func RequiresTemporalMediation(ms []store.Memory) bool {
	for _, m := range ms {
		if m.Metadata.Durability == "temporary" || len(ValidateOriginAnchors(m.Metadata.OriginAnchors)) > 0 {
			return true
		}
	}
	return false
}
