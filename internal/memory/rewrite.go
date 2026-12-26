package memory

import (
	"context"
	"errors"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/redact"
	"github.com/futuretea/tea-memory/internal/store"
)

const (
	defaultRewriteBudget = time.Duration(config.DefaultRewriteTimeoutMs) * time.Millisecond
	rewriteRestAfter     = 3
	rewriteRestFor       = 30 * time.Minute
)

const rewriteSystemPrompt = `You are a query optimizer for semantic memory search. Transform the user's message into English search terms.

## Key Rules
1. ALWAYS output in English, regardless of input language
2. Think: what stored facts would answer this question?
3. Memories are stored like: "User's name is John", "User works as engineer", "User likes Python"
4. For broad queries about the user, list multiple specific attributes

## Examples

"我叫什么" → "User's name is"
"What's my job?" → "User works as occupation job"
"我喜欢吃什么" → "User likes food eat"
"介绍一下我" → "User's name is, User works as, User likes, User lives in"
"Help me with React" → "User React programming frontend"
"我住在哪里" → "User lives in location city"
"Remember my favorite color?" → "User's favorite color is"
"你还记得我的爱好吗" → "User's hobbies are, User likes"
"Tell me about myself" → "User's name is, User works as, User lives in, User likes"
"What do you know about me?" → "User's name, User works, User lives, User likes, User prefers"

## Output
English only. Match the storage format. No quotes around output.`

// LLM abstracts single-turn completion calls used by query rewriting, extraction, and sleep synthesis.
type LLM interface {
	Complete(ctx context.Context, req llm.Request) (*llm.Response, error)
	ConfiguredModel() string
}

type rewriteStreak struct {
	overruns int
	until    time.Time
}

type rewriteBreaker struct {
	mu     sync.Mutex
	models map[string]*rewriteStreak
	nowFn  func() time.Time
}

func (b *rewriteBreaker) now() time.Time {
	if b.nowFn != nil {
		return b.nowFn()
	}
	return time.Now()
}

func (b *rewriteBreaker) isResting(model string) bool {
	if os.Getenv("TEA_MEMORY_REWRITE_ALWAYS") == "1" {
		return false
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.models == nil {
		return false
	}
	st := b.models[model]
	return st != nil && b.now().Before(st.until)
}

func (b *rewriteBreaker) record(model string, late bool, budget time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.models == nil {
		b.models = map[string]*rewriteStreak{}
	}
	if !late {
		delete(b.models, model)
		return
	}
	st := b.models[model]
	if st == nil {
		st = &rewriteStreak{}
		b.models[model] = st
	}
	st.overruns++
	if st.overruns >= rewriteRestAfter {
		st.until = b.now().Add(rewriteRestFor)
		log.Printf("[Memory] Query rewriting ran over %s %d times in a row for %s; resting for %s", budget, st.overruns, model, rewriteRestFor)
	}
}

type modelResolver interface {
	Resolve(overrideModel string) (*llm.ResolvedModel, error)
}

func (s *Service) effectiveRewriteBudget() time.Duration {
	if s.RewriteBudget > 0 {
		return s.RewriteBudget
	}
	if cfg := s.currentConfig(); cfg != nil && cfg.Memory.RewriteTimeoutMs > 0 {
		return time.Duration(cfg.Memory.RewriteTimeoutMs) * time.Millisecond
	}
	return defaultRewriteBudget
}

// resolveRewriteModel selects memory.rewriteModel when set (returning disabled
// on "disabled"/"none"), or falls back to memory.llmModel when unset.
func (s *Service) resolveRewriteModel() (breakerKey, overrideSpec string, ok bool) {
	if s.LLM == nil {
		return "", "", false
	}
	if cfg := s.currentConfig(); cfg != nil {
		if spec := strings.TrimSpace(cfg.Memory.RewriteModel); spec != "" {
			if strings.EqualFold(spec, "disabled") || strings.EqualFold(spec, "none") {
				return "", "", false
			}
			if mr, hasResolve := s.LLM.(modelResolver); hasResolve {
				rm, err := mr.Resolve(spec)
				if err != nil || rm == nil {
					if err != nil && !errors.Is(err, llm.ErrNoModel) {
						log.Printf("[Memory] Query rewrite model %q unavailable: %v", spec, err)
					}
					return "", "", false
				}
				return rm.ProviderID + ":" + rm.Model, spec, true
			}
			return spec, spec, true
		}
	}
	model := s.LLM.ConfiguredModel()
	if model == "" {
		return "", "", false
	}
	return model, "", true
}

// RewriteQuery expands a user query into English semantic search terms within a strict
// latency budget (default 3s, configurable via memory.rewriteTimeoutMs) protected by a
// 3-overrun / 30m per-model circuit breaker. Uses memory.rewriteModel when configured,
// falling back to memory.llmModel. On timeout, rest, missing LLM, or error it falls back
// to the original query.
func (s *Service) RewriteQuery(ctx context.Context, query string) (string, bool) {
	model, overrideSpec, ok := s.resolveRewriteModel()
	if !ok || s.rewrite.isResting(model) {
		return query, false
	}
	budget := s.effectiveRewriteBudget()
	rctx, cancel := context.WithTimeout(ctx, budget)
	resp, err := s.LLM.Complete(rctx, llm.Request{
		System: rewriteSystemPrompt,
		Prompt: redact.Text(query),
		Model:  overrideSpec,
	})
	late := rctx.Err() != nil && ctx.Err() == nil
	cancel()

	if late || err == nil {
		s.rewrite.record(model, late, budget)
	}
	if late {
		log.Printf("[Memory] Query rewriting exceeded %s; using original query", budget)
		return query, false
	}
	if err != nil {
		if !errors.Is(err, llm.ErrNoModel) {
			log.Printf("[Memory] Query rewriting failed: %v", err)
		}
		return query, false
	}
	rewritten := strings.TrimSpace(resp.Text)
	rewritten = strings.Trim(rewritten, `"'`)
	if rewritten == "" || rewritten == query {
		return query, false
	}
	return rewritten, true
}

// RetrieveRequest requests formatted prompt context for an upcoming agent turn.
type RetrieveRequest struct {
	Message        string   `json:"message"`
	ThreadID       string   `json:"threadId,omitempty"`
	UserIDs        []string `json:"userIds,omitempty"`
	AgentID        string   `json:"agentId,omitempty"`
	ProjectID      string   `json:"projectId,omitempty"`
	ProjectAliases []string `json:"projectAliases,omitempty"`
	OnlyProject    string   `json:"onlyProject,omitempty"`
	Limit          int      `json:"limit,omitempty"`
	Threshold      *float64 `json:"threshold,omitempty"`
	ExcludeIDs     []string `json:"excludeIds,omitempty"`
	RewriteQuery   *bool    `json:"rewriteQuery,omitempty"`
	Auto           bool     `json:"auto,omitempty"` // when true, honors cfg.Memory.Enabled && AutoRetrieve
}

// UsedMemory is a compact reference to one retrieved memory.
type UsedMemory struct {
	ID        string  `json:"id"`
	Content   string  `json:"content"`
	Score     float64 `json:"score"`
	ProjectID string  `json:"projectId,omitempty"`
}

// RetrieveResult carries the formatted prompt context block and retrieval metadata.
type RetrieveResult struct {
	Context          string       `json:"context"`
	UsedMemories     []UsedMemory `json:"usedMemories"`
	OriginalQuery    string       `json:"originalQuery"`
	RewrittenQuery   string       `json:"rewrittenQuery,omitempty"`
	ByWords          bool         `json:"byWords"`
	NoEmbeddingModel bool         `json:"noEmbeddingModel,omitempty"`
	Warning          string       `json:"warning,omitempty"`
	Skipped          string       `json:"skipped,omitempty"`
}

// Retrieve performs turn-time semantic retrieval (with optional query rewriting and
// lexical fallback) and formats hits into a non-persisted prompt context block.
func (s *Service) Retrieve(ctx context.Context, req RetrieveRequest) (*RetrieveResult, error) {
	msg := strings.TrimSpace(req.Message)
	if msg == "" {
		return nil, errors.New("message is required")
	}
	cfg := s.currentConfig()
	if req.Auto && cfg != nil && (!cfg.Memory.Enabled || !cfg.Memory.AutoRetrieve) {
		return &RetrieveResult{
			UsedMemories:  []UsedMemory{},
			OriginalQuery: msg,
			Skipped:       "memory auto-retrieve disabled",
		}, nil
	}
	limit := req.Limit
	if limit <= 0 {
		if cfg != nil && cfg.Memory.MaxRetrievedMemories > 0 {
			limit = cfg.Memory.MaxRetrievedMemories
		} else {
			limit = 5
		}
	}
	threshold := 0.0
	if req.Threshold != nil {
		threshold = *req.Threshold
	} else if cfg != nil && cfg.Memory.SimilarityThreshold > 0 {
		threshold = cfg.Memory.SimilarityThreshold
	}

	sr, err := s.Search(ctx, SearchRequest{
		Query:          msg,
		Limit:          limit,
		Threshold:      threshold,
		ThreadID:       req.ThreadID,
		UserIDs:        req.UserIDs,
		AgentID:        req.AgentID,
		ProjectID:      req.ProjectID,
		ProjectAliases: req.ProjectAliases,
		OnlyProject:    req.OnlyProject,
		ExcludeIDs:     req.ExcludeIDs,
		RewriteQuery:   req.RewriteQuery,
	})
	if err != nil {
		return nil, err
	}
	used := make([]UsedMemory, len(sr.Results))
	for i, r := range sr.Results {
		used[i] = UsedMemory{
			ID:        r.ID,
			Content:   r.Content,
			Score:     r.Score,
			ProjectID: r.ProjectID,
		}
	}
	ctxText := ""
	if len(sr.Results) > 0 {
		ctxText = FormatMemoriesForContext(sr.Results, req.ProjectID)
	}
	return &RetrieveResult{
		Context:          ctxText,
		UsedMemories:     used,
		OriginalQuery:    sr.OriginalQuery,
		RewrittenQuery:   sr.RewrittenQuery,
		ByWords:          sr.ByWords,
		NoEmbeddingModel: sr.NoEmbeddingModel,
		Warning:          sr.Warning,
	}, nil
}

// FormatMemoriesForContext builds the agent prompt section containing chronology rules,
// project isolation labels, tags, durability flags, and a partial-recall reminder.
func FormatMemoriesForContext(results []store.ScoredMemory, currentProject string) string {
	lines := make([]string, len(results))
	hasOtherProject := false
	hasAnyProject := false
	for i, r := range results {
		tags := ""
		if len(r.Metadata.Tags) > 0 {
			tags = " [" + strings.Join(r.Metadata.Tags, ", ") + "]"
		}
		dur := ""
		if r.Metadata.Durability == "temporary" {
			dur = " (temporary)"
		}
		projLabel := ""
		if currentProject != "" && r.ProjectID != "" {
			hasAnyProject = true
			if r.ProjectSame != nil && *r.ProjectSame {
				projLabel = " (this project)"
			} else {
				hasOtherProject = true
				projLabel = " (from another project: " + r.ProjectID + ")"
			}
		}
		tc := FormatTemporalContext(r.CreatedAt, r.Metadata.OriginAnchors)
		lines[i] = strconv.Itoa(i+1) + ". " + r.Content + tags + dur + projLabel + " " + tc
	}
	rules := MemoryTimeRules
	if currentProject != "" && hasAnyProject {
		pr := "This conversation is in the project \"" + currentProject + "\"."
		if hasOtherProject {
			pr += " A memory marked \"from another project\" is about that other project (possibly a sibling repo of the same product): never apply it to this project or answer this project's questions from it; check this workspace's own files instead."
		}
		rules += "\n\n" + pr
	}
	return "## Relevant Memories\nThe following are relevant memories from previous conversations:\n\n" +
		rules + "\n\n" +
		strings.Join(lines, "\n") +
		"\n\nUse these memories to provide more personalized and contextual responses. Note: memories marked as \"(temporary)\" may be outdated - use them with appropriate caution and consider their creation time. If any memory conflicts with current workspace code, tests, or repository instructions (such as AGENTS.md or CONTRACT.md), trust the current files over the memory.\n\n" +
		"NOTE: This is only the small subset of memories auto-retrieved for the current message — NOT your complete memory, and it may be missing something relevant. Don't rely on it alone: if you need something not covered here, don't assume it doesn't exist — run `tea-memory search \"<query>\"` to recall more."
}
