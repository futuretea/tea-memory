package memory

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strings"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

const (
	sameProjectBoost    = 0.05
	otherProjectPenalty = 0.15
	hybridLexWeight     = 0.15
)

// SearchRequest defines semantic/lexical search parameters and scope filters.
type SearchRequest struct {
	Query          string   `json:"query"`
	Limit          int      `json:"limit,omitempty"`
	Threshold      float64  `json:"threshold,omitempty"`
	ThreadID       string   `json:"threadId,omitempty"`
	UserIDs        []string `json:"userIds,omitempty"`
	AgentID        string   `json:"agentId,omitempty"`
	ProjectID      string   `json:"projectId,omitempty"`
	ProjectAliases []string `json:"projectAliases,omitempty"`
	OnlyProject    string   `json:"onlyProject,omitempty"`
	Tags           []string `json:"tags,omitempty"`
	ExcludeIDs     []string `json:"excludeIds,omitempty"`
	RecordAccess   *bool    `json:"recordAccess,omitempty"`
	RewriteQuery   *bool    `json:"rewriteQuery,omitempty"`
}

// SearchResult returns ranked memories and degradation diagnostics.
type SearchResult struct {
	Results          []store.ScoredMemory `json:"results"`
	OriginalQuery    string               `json:"originalQuery"`
	RewrittenQuery   string               `json:"rewrittenQuery,omitempty"`
	ByWords          bool                 `json:"byWords"`
	NoEmbeddingModel bool                 `json:"noEmbeddingModel,omitempty"`
	Warning          string               `json:"warning,omitempty"`
}

// Search executes semantic vector retrieval, gracefully falling back to CJK-aware
// lexical ranking when no embedder works, vectors are absent, or dimensions differ.
func (s *Service) Search(ctx context.Context, req SearchRequest) (*SearchResult, error) {
	q := strings.TrimSpace(req.Query)
	if q == "" {
		return nil, errors.New("query is required")
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 10
	}
	threshold := max(req.Threshold, 0)

	p, noEmbedder, warn := s.resolveSearchEmbedder()
	if p == nil {
		return s.searchByWords(ctx, q, req, limit, noEmbedder, warn, wordLookup)
	}
	memCnt, vecCnt, err := s.vectorCoverage(ctx)
	if err != nil {
		return nil, err
	}

	// Compute query vector so missing local models / broken remote providers
	// always report a clear fallback warning (even when memory_embeddings is empty).
	qVec, rewritten, noEmbedder, warn := s.embedSearchQuery(ctx, p, q, vecCnt, req)
	if qVec == nil {
		return s.searchByWords(ctx, q, req, limit, noEmbedder, warn, wordLookup)
	}
	if memCnt == 0 {
		return &SearchResult{Results: []store.ScoredMemory{}, OriginalQuery: q, ByWords: false}, nil
	}
	if vecCnt < memCnt {
		// Trigger tracked background backfill whenever ANY memory lacks a vector.
		s.triggerFillVectors()
	}
	if vecCnt == 0 {
		return s.searchByWords(ctx, q, req, limit, false, "vectors are being backfilled in the background", wordLookup)
	}

	lexHits := s.lexicalHits(ctx, q, memCnt)
	return s.searchWithVectors(ctx, q, rewritten, qVec, lexHits, req, threshold, limit)
}

func (s *Service) resolveSearchEmbedder() (*embeddings.Provider, bool, string) {
	if s.Embedder == nil {
		return nil, true, "no embedding model configured"
	}
	p, err := s.Embedder.Resolve()
	if err == nil {
		return p, false, ""
	}
	if errors.Is(err, embeddings.ErrNoProvider) {
		return nil, true, "no embedding model configured"
	}
	return nil, false, err.Error()
}

func (s *Service) embedSearchQuery(ctx context.Context, p *embeddings.Provider, q string, vecCnt int, req SearchRequest) ([]float32, string, bool, string) {
	searchQuery := q
	rewritten := ""
	if vecCnt > 0 && s.shouldRewrite(req) {
		if rq, ok := s.RewriteQuery(ctx, q); ok {
			searchQuery = rq
			rewritten = rq
		}
	}
	qVec, err := s.Embedder.EmbedWith(ctx, p, searchQuery)
	if err == nil {
		return qVec, rewritten, false, ""
	}
	if errors.Is(err, embeddings.ErrModelNotDownloaded) {
		return nil, "", true, err.Error() + " (run `tea-memory models download`)"
	}
	return nil, "", false, err.Error()
}

func (s *Service) searchWithVectors(ctx context.Context, q, rewritten string, qVec []float32, lexHits []scoredID, req SearchRequest, threshold float64, limit int) (*SearchResult, error) {
	excluded := buildExcludeSet(req.ExcludeIDs)
	fetch := limit
	if hasSearchFilters(req) {
		fetch = max(limit*4, 40) + min(len(excluded), 500)
	}
	hits, err := s.cache.searchHybrid(ctx, s.DB.SQL(), qVec, lexHits, hybridLexWeight, threshold, fetch)
	if err != nil {
		var mismatch *errDimMismatch
		if errors.As(err, &mismatch) {
			// A write may have changed the text along with the vector dimensions.
			return s.searchByWords(ctx, q, req, limit, false, mismatch.Error(), wordRecheck)
		}
		return nil, err
	}
	results, err := s.hydrateAndRank(ctx, hits, req, limit, excluded)
	if err != nil {
		return nil, err
	}
	return &SearchResult{
		Results:        results,
		OriginalQuery:  q,
		RewrittenQuery: rewritten,
		ByWords:        false,
	}, nil
}

func hasSearchFilters(req SearchRequest) bool {
	return req.AgentID != "" || hasProjectScope(req.ProjectID, req.ProjectAliases) || req.OnlyProject != "" ||
		len(req.UserIDs) > 0 || len(req.Tags) > 0 || req.ThreadID != "" || len(req.ExcludeIDs) > 0
}

func hasProjectScope(projectID string, aliases []string) bool {
	if strings.TrimSpace(projectID) != "" {
		return true
	}
	for _, a := range aliases {
		if strings.TrimSpace(a) != "" {
			return true
		}
	}
	return false
}

func matchesProject(memProject, projectID string, aliases []string) bool {
	memProject = strings.TrimSpace(memProject)
	if memProject == "" {
		return false
	}
	if p := strings.TrimSpace(projectID); p != "" && strings.EqualFold(memProject, p) {
		return true
	}
	for _, a := range aliases {
		if s := strings.TrimSpace(a); s != "" && strings.EqualFold(memProject, s) {
			return true
		}
	}
	return false
}

func buildExcludeSet(ids []string) map[string]struct{} {
	if len(ids) == 0 {
		return nil
	}
	out := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		if s := strings.TrimSpace(id); s != "" {
			out[s] = struct{}{}
		}
	}
	return out
}

func collectCandidateIDs(hits []scoredID, excludeSet map[string]struct{}) ([]string, map[string]int) {
	positions := make(map[string]int, len(hits))
	ids := make([]string, 0, len(hits))
	for i, h := range hits {
		if _, excluded := excludeSet[h.id]; excluded {
			continue
		}
		ids = append(ids, h.id)
		positions[h.id] = i
	}
	return ids, positions
}

func (s *Service) shouldRewrite(req SearchRequest) bool {
	if req.RewriteQuery != nil {
		return *req.RewriteQuery
	}
	if cfg := s.currentConfig(); cfg != nil {
		return cfg.Memory.QueryRewriting
	}
	return false
}

func (s *Service) vectorCoverage(ctx context.Context) (memories, vectors int, err error) {
	if err := s.DB.SQL().QueryRowContext(ctx, `SELECT COUNT(*) FROM memories`).Scan(&memories); err != nil {
		return 0, 0, err
	}
	if err := s.DB.SQL().QueryRowContext(ctx, `SELECT COUNT(*) FROM memory_embeddings WHERE memory_id IN (SELECT id FROM memories)`).Scan(&vectors); err != nil {
		return 0, 0, err
	}
	return memories, vectors, nil
}

func (s *Service) searchByWords(ctx context.Context, q string, req SearchRequest, limit int, noEmbedder bool, warn string, pass wordPass) (*SearchResult, error) {
	count, err := s.DB.CountMemories(ctx, store.ListFilter{})
	if err != nil {
		return nil, err
	}
	hits, err := s.rankedWords(ctx, textWords(q), count, pass)
	if err != nil {
		return nil, err
	}
	results, err := s.hydrateAndRank(ctx, hits, req, limit, buildExcludeSet(req.ExcludeIDs))
	if err != nil {
		return nil, err
	}
	return &SearchResult{
		Results:          results,
		OriginalQuery:    q,
		ByWords:          true,
		NoEmbeddingModel: noEmbedder,
		Warning:          warn,
	}, nil
}

func (s *Service) lexicalHits(ctx context.Context, q string, count int) []scoredID {
	words := textWords(q)
	if len(words.terms) == 0 {
		return nil
	}
	hits, err := s.rankedWords(ctx, words, count, wordLookup)
	if err != nil {
		return nil
	}
	return hits
}

// The count is only a capacity hint. Release the connection before tokenizing
// so concurrent searches can rank independently even on a single connection.
func (s *Service) readWordRows(ctx context.Context, count int) ([]store.WordRow, error) {
	rows, err := s.DB.SQL().QueryContext(ctx, `SELECT id, content FROM memories ORDER BY created_at DESC, rowid ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]store.WordRow, 0, count)
	var r store.WordRow
	for rows.Next() {
		if err := rows.Scan(&r.ID, &r.Content); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *Service) hydrateAndRank(ctx context.Context, hits []scoredID, req SearchRequest, limit int, excluded map[string]struct{}) ([]store.ScoredMemory, error) {
	if len(hits) == 0 {
		return []store.ScoredMemory{}, nil
	}
	ids, positions := collectCandidateIDs(hits, excluded)
	if len(ids) == 0 {
		return []store.ScoredMemory{}, nil
	}
	mems, err := s.DB.GetMemoriesByIDs(ctx, ids)
	if err != nil {
		return nil, err
	}
	type rankedItem struct {
		index, position int
		rank            float64
		same            bool
	}
	scoped := hasProjectScope(req.ProjectID, req.ProjectAliases)
	items := make([]rankedItem, 0, len(mems))
	for i := range mems {
		m := &mems[i]
		if !matchesFilter(*m, req) {
			continue
		}
		position := positions[m.ID]
		item := rankedItem{index: i, position: position, rank: hits[position].score}
		if scoped && m.ProjectID != "" {
			item.same = matchesProject(m.ProjectID, req.ProjectID, req.ProjectAliases)
			if item.same {
				item.rank += sameProjectBoost
			} else {
				item.rank -= otherProjectPenalty
			}
		}
		items = append(items, item)
	}
	// SQLite's IN query does not preserve candidate order. Restore it for ties.
	slices.SortFunc(items, func(a, b rankedItem) int {
		return cmp.Or(cmp.Compare(b.rank, a.rank), cmp.Compare(a.position, b.position))
	})
	items = items[:min(len(items), limit)]
	out := make([]store.ScoredMemory, len(items))
	for i, it := range items {
		m := mems[it.index]
		out[i] = store.ScoredMemory{Memory: m, Score: min(hits[it.position].score, 1)}
		if scoped && m.ProjectID != "" {
			out[i].ProjectSame = new(it.same)
		}
		ids[i] = m.ID
	}
	if req.RecordAccess == nil || *req.RecordAccess {
		_ = s.DB.BumpAccessCounts(ctx, ids[:len(items)])
	}
	return out, nil
}

func matchesOnlyProject(memProject string, req SearchRequest) bool {
	if req.OnlyProject == "" {
		return true
	}
	var aliases []string
	if req.ProjectID == "" || strings.EqualFold(req.OnlyProject, req.ProjectID) {
		aliases = req.ProjectAliases
	}
	return matchesProject(memProject, req.OnlyProject, aliases)
}

func matchesFilter(m store.Memory, req SearchRequest) bool {
	if req.ThreadID != "" && m.ThreadID != req.ThreadID {
		return false
	}
	if len(req.UserIDs) > 0 && m.UserID != "" && !slices.Contains(req.UserIDs, m.UserID) {
		return false
	}
	if req.AgentID != "" && m.AgentID != req.AgentID {
		return false
	}
	if !matchesOnlyProject(m.ProjectID, req) {
		return false
	}
	if len(req.Tags) > 0 {
		matched := false
		for _, want := range req.Tags {
			if slices.Contains(m.Metadata.Tags, want) {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}
