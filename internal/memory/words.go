package memory

import (
	"context"
	"errors"
	"log"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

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
	return r >= utf8.RuneSelf && unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

// scanIdentifier emits the whole word and splits camelCase, acronyms and
// letter/digit boundaries (e.g. HTTPServer2 -> HTTP, Server, 2).
func scanIdentifier(run string, emit func(string, float64)) {
	lower := strings.ToLower(run)
	emitNonCJKToken(lower, 1, emit)
	start := 0
	ascii := true
	emitPart := func(end int) {
		// Lowercasing non-ASCII text can change byte offsets.
		if ascii {
			emitNonCJKToken(lower[start:end], identPartWeight, emit)
		} else {
			emitNonCJKToken(strings.ToLower(run[start:end]), identPartWeight, emit)
		}
		start = end
	}
	var prev rune
	for i, cur := range run {
		if identifierBoundary(prev, cur, run[i:]) {
			emitPart(i)
		}
		if cur >= utf8.RuneSelf {
			ascii = false
		}
		prev = cur
	}
	if start > 0 {
		emitPart(len(run))
	}
}

func identifierBoundary(prev, cur rune, tail string) bool {
	switch {
	case cur >= 'a' && cur <= 'z':
		return unicode.IsDigit(prev)
	case unicode.IsLower(prev) && unicode.IsUpper(cur):
		return true
	case unicode.IsUpper(prev) && unicode.IsUpper(cur):
		next, _ := utf8.DecodeRuneInString(tail[utf8.RuneLen(cur):])
		return unicode.IsLower(next)
	case unicode.IsDigit(cur):
		return unicode.IsLetter(prev)
	default:
		return unicode.IsDigit(prev) && unicode.IsLetter(cur)
	}
}

func emitNonCJKToken(w string, weight float64, emit func(string, float64)) {
	first, size := utf8.DecodeRuneInString(w)
	if (size == len(w) && !unicode.IsDigit(first)) || stopWords[w] {
		return
	}
	if n := len(w); n > 3 && w[n-1] == 's' && w[n-2] != 's' {
		w = w[:n-1]
	}
	emit(w, weight)
}

func scanCJK(run string, emit func(string, float64)) {
	if stopWords[run] {
		return
	}
	prev, prevStop := 0, false
	for i, r := range run {
		end := i + utf8.RuneLen(r)
		stop := stopChars[r]
		if !stop {
			emit(run[i:end], cjkCharWeight)
		}
		if i > 0 {
			pair := run[prev:end]
			switch {
			case stopWords[pair], prevStop && stop:
			case prevStop, stop:
				emit(pair, 0.5)
			default:
				emit(pair, 1)
			}
		}
		prev, prevStop = i, stop
	}
}

// scanWords emits whole words and identifier parts, or CJK characters and pairs.
// Slice runs from the input so scanning a document needs no token map or rune buffer.
func scanWords(text string, emit func(string, float64)) {
	start := -1
	cjk := false
	flush := func(end int) {
		if start < 0 {
			return
		}
		run := text[start:end]
		if cjk {
			scanCJK(run, emit)
		} else {
			scanIdentifier(run, emit)
		}
		start = -1
	}
	for i, r := range text {
		nextCJK := isCJK(r)
		if !nextCJK && !unicode.IsLetter(r) && !unicode.IsDigit(r) && (r < utf8.RuneSelf || !unicode.IsMark(r)) {
			flush(i)
			continue
		}
		if nextCJK != cjk {
			flush(i)
			cjk = nextCJK
		}
		if start < 0 {
			start = i
		}
	}
	flush(len(text))
}

type wordQuery struct {
	terms    map[string]float64
	question bool
}

func textWords(text string) wordQuery {
	out := map[string]float64{}
	scanWords(text, func(word string, weight float64) {
		out[word] = max(out[word], weight)
	})
	return wordQuery{terms: out, question: isProseQuestion(text)}
}

// Only allocate score slots for rows containing a query term or an alternative.
// Keep the original row indices in scan order and count each term once per row.
func matchingRows(q wordQuery, related map[string]wordFamily, rows []store.WordRow) ([]int, map[string][]int) {
	postings := queryPostings(q, related)
	var matched []int
	for index, row := range rows {
		i := len(matched)
		scanWords(row.Content, func(word string, _ float64) {
			indices, ok := postings[word]
			if !ok || len(indices) > 0 && indices[len(indices)-1] == i {
				return
			}
			if len(matched) == i {
				matched = append(matched, index)
			}
			postings[word] = append(indices, i)
		})
	}
	return matched, postings
}

func queryPostings(q wordQuery, related map[string]wordFamily) map[string][]int {
	postings := make(map[string][]int, len(q.terms))
	for word := range q.terms {
		postings[word] = nil
	}
	for _, group := range related {
		for _, word := range group.terms {
			postings[word] = nil
		}
	}
	return postings
}

type wordScore struct {
	sum, correction, shared float64
	discount, bonus         float64
	lastTerm                int
}

// Only literal matches count toward the existing overlap and IDF thresholds.
// Related evidence cannot outweigh the literal evidence or add more than one word.
func (s wordScore) score(least, total, denominator float64) float64 {
	if s.shared < least || s.sum/total < wordsThreshold {
		return 0
	}
	literal := min(s.sum-s.discount, denominator)
	// Partial credit can close at most half the gap to a full literal hit.
	bonus := min(literal, s.bonus, 1, (denominator-literal)/2)
	return (literal + bonus) / denominator
}

// rankByWords scores rows against query using IDF-weighted lexical overlap.
func rankByWords(q wordQuery, rows []store.WordRow) []scoredID {
	if len(q.terms) == 0 || len(rows) == 0 {
		return nil
	}
	related := relatedWords(q.terms)
	matched, postings := matchingRows(q, related, rows)
	return scoreWords(q, rows, related, matched, postings)
}

func scoreWords(q wordQuery, rows []store.WordRow, related map[string]wordFamily, matched []int, postings map[string][]int) []scoredID {
	if len(matched) == 0 {
		return nil
	}
	scores := make([]wordScore, len(matched))
	n := float64(len(rows))
	logN := math.Log(1 + n)
	least, total, framing := 0.0, 0.0, 0.0
	// Sum in a fixed order so map iteration cannot break ties via rounding.
	for index, word := range slices.Sorted(maps.Keys(q.terms)) {
		base := q.terms[word]
		ids := postings[word]
		weight := base
		if len(ids) > 0 {
			weight = base * math.Log(1+n/float64(len(ids))) / logN
		}
		discount := q.framingDiscount(word, weight)
		least += base
		total += weight
		framing += discount
		for _, i := range ids {
			// Kahan summation keeps repeated fractional weights from breaking ties.
			s := &scores[i]
			y := weight - s.correction
			next := s.sum + y
			s.correction = (next - s.sum) - y
			s.sum = next
			s.shared += base
			s.discount += discount
			s.lastTerm = index + 1
		}
		related[word].credit(scores, postings, index+1, weight)
	}
	least = min(least, wordsShared)
	denominator := min(total-framing, wordsEnough)
	total = min(total, wordsEnough)

	hits := topHits{limit: wordsLook}
	for i, s := range scores {
		if score := s.score(least, total, denominator); score > 0 {
			hits.add(rows[matched[i]].ID, score)
		}
	}
	return hits.trim()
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
