package memory

import (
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
	Query        string   `json:"query"`
	Limit        int      `json:"limit,omitempty"`
	Threshold    float64  `json:"threshold,omitempty"`
	ThreadID     string   `json:"threadId,omitempty"`
	UserIDs      []string `json:"userIds,omitempty"`
	AgentID      string   `json:"agentId,omitempty"`
	ProjectID    string   `json:"projectId,omitempty"`
	OnlyProject  string   `json:"onlyProject,omitempty"`
	Tags         []string `json:"tags,omitempty"`
	RecordAccess *bool    `json:"recordAccess,omitempty"`
	RewriteQuery *bool    `json:"rewriteQuery,omitempty"`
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
		return s.searchByWords(ctx, q, req, limit, noEmbedder, warn)
	}
	memCnt, vecCnt, err := s.vectorCoverage(ctx)
	if err != nil {
		return nil, err
	}

	// Compute query vector so missing local models / broken remote providers
	// always report a clear fallback warning (even when memory_embeddings is empty).
	qVec, rewritten, noEmbedder, warn := s.embedSearchQuery(ctx, p, q, vecCnt, req)
	if qVec == nil {
		return s.searchByWords(ctx, q, req, limit, noEmbedder, warn)
	}
	if memCnt == 0 {
		return &SearchResult{Results: []store.ScoredMemory{}, OriginalQuery: q, ByWords: false}, nil
	}
	if vecCnt < memCnt {
		// Trigger tracked background backfill whenever ANY memory lacks a vector.
		s.triggerFillVectors()
	}
	if vecCnt == 0 {
		return s.searchByWords(ctx, q, req, limit, false, "vectors are being backfilled in the background")
	}

	return s.searchWithVectors(ctx, q, rewritten, qVec, req, threshold, limit)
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

func (s *Service) searchWithVectors(ctx context.Context, q, rewritten string, qVec []float32, req SearchRequest, threshold float64, limit int) (*SearchResult, error) {
	fetch := limit
	if hasSearchFilters(req) {
		fetch = max(limit*4, 40)
	}
	lexHits := s.lexicalHits(ctx, q)
	hits, err := s.cache.searchHybrid(ctx, s.DB.SQL(), qVec, lexHits, hybridLexWeight, threshold, fetch)
	if err != nil {
		var mismatch *errDimMismatch
		if errors.As(err, &mismatch) {
			return s.searchByWords(ctx, q, req, limit, false, mismatch.Error())
		}
		return nil, err
	}
	results, err := s.hydrateAndRank(ctx, hits, req, limit)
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
	return req.AgentID != "" || req.ProjectID != "" || req.OnlyProject != "" || len(req.UserIDs) > 0 || len(req.Tags) > 0 || req.ThreadID != ""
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

func (s *Service) searchByWords(ctx context.Context, q string, req SearchRequest, limit int, noEmbedder bool, warn string) (*SearchResult, error) {
	rows, err := s.allWordRows(ctx)
	if err != nil {
		return nil, err
	}
	hits := rankByWords(q, rows)
	results, err := s.hydrateAndRank(ctx, hits, req, limit)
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

func (s *Service) lexicalHits(ctx context.Context, q string) []scoredID {
	if len(textWords(q)) == 0 {
		return nil
	}
	rows, err := s.allWordRows(ctx)
	if err != nil || len(rows) == 0 {
		return nil
	}
	return rankByWords(q, rows)
}

func (s *Service) allWordRows(ctx context.Context) ([]store.WordRow, error) {
	rows, err := s.DB.SQL().QueryContext(ctx, `SELECT id, content FROM memories ORDER BY created_at DESC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []store.WordRow
	for rows.Next() {
		var r store.WordRow
		if err := rows.Scan(&r.ID, &r.Content); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *Service) hydrateAndRank(ctx context.Context, hits []scoredID, req SearchRequest, limit int) ([]store.ScoredMemory, error) {
	if len(hits) == 0 {
		return []store.ScoredMemory{}, nil
	}
	scores := make(map[string]float64, len(hits))
	ids := make([]string, len(hits))
	for i, h := range hits {
		ids[i] = h.id
		scores[h.id] = h.score
	}
	mems, err := s.DB.GetMemoriesByIDs(ctx, ids)
	if err != nil {
		return nil, err
	}
	type rankedItem struct {
		sm   store.ScoredMemory
		rank float64
	}
	items := make([]rankedItem, 0, len(mems))
	for _, m := range mems {
		if !matchesFilter(m, req) {
			continue
		}
		score := scores[m.ID]
		rank := score
		var same *bool
		if req.ProjectID != "" && m.ProjectID != "" {
			isSame := m.ProjectID == req.ProjectID
			same = &isSame
			if isSame {
				rank += sameProjectBoost
			} else {
				rank -= otherProjectPenalty
			}
		}
		items = append(items, rankedItem{
			sm:   store.ScoredMemory{Memory: m, Score: min(score, 1.0), ProjectSame: same},
			rank: rank,
		})
	}
	slices.SortStableFunc(items, func(a, b rankedItem) int {
		switch {
		case b.rank > a.rank:
			return 1
		case b.rank < a.rank:
			return -1
		default:
			return 0
		}
	})
	if len(items) > limit {
		items = items[:limit]
	}
	out := make([]store.ScoredMemory, len(items))
	hitIDs := make([]string, len(items))
	for i, it := range items {
		out[i] = it.sm
		hitIDs[i] = it.sm.ID
	}
	if req.RecordAccess == nil || *req.RecordAccess {
		_ = s.DB.BumpAccessCounts(ctx, hitIDs)
	}
	return out, nil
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
	if req.OnlyProject != "" && !strings.EqualFold(m.ProjectID, req.OnlyProject) {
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
