package memory

import (
	"context"
	"slices"
	"strings"
	"sync"

	"github.com/futuretea/tea-memory/internal/store"
)

// wordCache retains one ordered corpus per service. The direct scan handles
// one-shot CLI use and changing corpora without building a throwaway index.
type wordCache struct {
	mu          sync.Mutex
	rows        []store.WordRow
	buildBudget int
	postings    wordPostings
}

// A dimension mismatch rechecks the corpus within the same search; it is
// not a second request that warrants building an index.
type wordPass uint8

const (
	wordLookup wordPass = iota
	wordRecheck
)

// Store pointers so appending a row never replaces an owned key with a
// substring that keeps an entire lowercased identifier alive.
type wordPostings map[string]*wordList

type wordList struct {
	rows []int
}

func (s *Service) rankedWords(ctx context.Context, q wordQuery, count int, pass wordPass) ([]scoredID, error) {
	rows, err := s.readWordRows(ctx, count)
	if err != nil {
		return nil, err
	}
	if len(q.terms) == 0 || ctx.Err() != nil {
		return nil, ctx.Err()
	}
	postings, err := s.indexedPostings(ctx, rows, pass)
	if err != nil {
		return nil, err
	}
	if postings == nil {
		return rankByWords(q, rows), nil
	}
	related := relatedWords(q.terms)
	lists := queryPostings(q, related)
	matched := compactPostings(postings, lists, len(rows))
	return scoreWords(q, rows, related, matched, lists), nil
}

// Compare IDs, content and order from a single SQLite read, including writes
// from other processes that preserve the timestamp and number of rows.
func (s *Service) indexedPostings(ctx context.Context, rows []store.WordRow, pass wordPass) (wordPostings, error) {
	c := &s.words
	c.mu.Lock()
	if s.isClosed() {
		c.mu.Unlock()
		return nil, nil
	}
	if !slices.Equal(c.rows, rows) {
		c.rows, c.postings = nil, nil
		c.buildBudget = wordCacheBudget - wordRowsCost(rows)
		if c.buildBudget > 0 {
			c.rows = rows
		}
		c.mu.Unlock()
		return nil, nil
	}
	if pass == wordRecheck || c.buildBudget <= 0 || len(rows) == 0 {
		postings := c.postings
		c.mu.Unlock()
		return postings, nil
	}

	// Claim one attempt per corpus. Other requests scan rather than wait;
	// a cancelled or oversized build must not keep delaying later requests.
	budget, corpus := c.buildBudget, c.rows
	c.buildBudget = 0
	c.mu.Unlock()
	postings, err := buildPostings(ctx, corpus, budget)
	if err != nil {
		return nil, err
	}
	// A concurrent read may have replaced the corpus, or Close cleared it.
	c.mu.Lock()
	if len(c.rows) > 0 && &c.rows[0] == &corpus[0] {
		c.postings = postings
	}
	c.mu.Unlock()
	return postings, nil
}

// Estimate retained data, not an exact heap limit. A large vocabulary can
// cost much more than the text itself. Over budget, use the same direct scan.
const wordCacheBudget = 32 << 20

func wordRowsCost(rows []store.WordRow) int {
	cost := cap(rows) * 32 // two string headers per row
	for _, row := range rows {
		cost += len(row.ID) + len(row.Content)
	}
	return cost
}

func buildPostings(ctx context.Context, rows []store.WordRow, budget int) (wordPostings, error) {
	postings := make(wordPostings)
	for i, row := range rows {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		scanWords(row.Content, func(word string, _ float64) {
			if budget < 0 {
				return
			}
			list := postings[word]
			if list == nil {
				budget -= 112 + len(word) // map entry, slice header and owned key
				if budget < 0 {
					return
				}
				list = new(wordList)
				postings[strings.Clone(word)] = list
			} else if list.rows[len(list.rows)-1] == i {
				return
			}
			budget -= 16 // row index and slice growth
			list.rows = append(list.rows, i)
		})
		if budget < 0 {
			return nil, ctx.Err()
		}
	}
	return postings, ctx.Err()
}

// Translate corpus positions into consecutive score slots in original scan
// order. Only the query's lists are copied; the shared index is immutable.
func compactPostings(index wordPostings, lists map[string][]int, count int) []int {
	var slots []int
	total := 0
	for word := range lists {
		list := index[word]
		if list == nil {
			continue
		}
		if slots == nil {
			slots = make([]int, count)
		}
		lists[word] = list.rows
		for _, i := range list.rows {
			if slots[i] == 0 {
				total++
				slots[i] = 1
			}
		}
	}
	matched := make([]int, 0, total)
	for i, v := range slots {
		if v != 0 {
			slots[i] = len(matched)
			matched = append(matched, i)
		}
	}
	for word, src := range lists {
		dst := make([]int, len(src))
		for i, j := range src {
			dst[i] = slots[j]
		}
		lists[word] = dst
	}
	return matched
}
