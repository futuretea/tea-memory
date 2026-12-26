package memory

import (
	"slices"
	"strings"
	"unicode"
)

// Related terms can support a literal match, but never create one. A context
// term, if set, must occur in both texts (e.g. token vs. API token).
type wordFamily struct {
	context string
	terms   []string
}

var relatedTerms = []wordFamily{
	{terms: []string{"merge", "merging", "consolidate", "consolidation", "合并", "整合"}},
	{terms: []string{"auth", "authentication", "login", "登录", "认证"}},
	{terms: []string{"credential", "凭据", "凭证", "密钥"}},
	{terms: []string{"cancel", "canceled", "cancelled", "cancellation", "取消"}},
	{terms: []string{"slow", "latency", "延迟", "缓慢"}},
	{context: "api", terms: []string{"key", "token"}},
}

// If a query names multiple forms, preserve the distinction between them.
func (f wordFamily) queryTerm(q map[string]float64) string {
	if f.context != "" && q[f.context] == 0 {
		return ""
	}
	var term string
	for _, word := range f.terms {
		if q[word] == 0 {
			continue
		}
		if term != "" || q[word] != 1 {
			return ""
		}
		term = word
	}
	return term
}

func relatedWords(q map[string]float64) map[string]wordFamily {
	groups := make(map[string]wordFamily)
	for _, family := range relatedTerms {
		if term := family.queryTerm(q); term != "" {
			groups[term] = family
		}
	}
	return groups
}

// Literal matches take precedence. Credit at most one alternative per term.
func (f wordFamily) credit(scores []wordScore, matches map[string][]int, term int, weight float64) {
	for _, alias := range f.terms {
		for _, i := range matches[alias] {
			s := &scores[i]
			if s.lastTerm == term {
				continue
			}
			if f.context != "" {
				if _, ok := slices.BinarySearch(matches[f.context], i); !ok {
					continue
				}
			}
			s.bonus += weight / 2
			s.lastTerm = term
		}
	}
}

// Keep code-like queries literal: splitting a name like before_agent_start
// produces ordinary words, but its prefix distinguishes it from other hooks.
func isProseQuestion(text string) bool {
	end := strings.IndexFunc(text, unicode.IsSpace)
	if end < 0 || strings.ContainsAny(strings.TrimRight(text, ".?!"), "_-./`:") {
		return false
	}
	switch strings.ToLower(text[:end]) {
	case "how", "what", "why", "where", "when", "which", "can", "could", "should", "do", "does":
		return true
	}
	return false
}

// Framing words keep one eighth of their weight in longer questions. Leave
// bare commands, short lookups and identifier parts (e.g. Run in RunWorker) alone.
func (q wordQuery) framingDiscount(word string, weight float64) float64 {
	if !q.question || len(q.terms) < 3 || q.terms[word] != 1 {
		return 0
	}
	switch word {
	case "before", "after", "during", "run", "use", "change":
		return weight * 7 / 8
	}
	return 0
}
