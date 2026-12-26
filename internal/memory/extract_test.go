package memory

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/store"
)

type fakeLLM struct {
	model string
	mu    sync.Mutex
	calls []llm.Request
	fn    func(ctx context.Context, req llm.Request) (*llm.Response, error)
}

func (f *fakeLLM) ConfiguredModel() string { return f.model }

func (f *fakeLLM) Complete(ctx context.Context, req llm.Request) (*llm.Response, error) {
	f.mu.Lock()
	f.calls = append(f.calls, req)
	f.mu.Unlock()
	return f.fn(ctx, req)
}

func TestLanguageDetectionAndCodeExclusion(t *testing.T) {
	// Chinese prose mentioning long ASCII file paths & fenced code MUST still detect as Chinese.
	sample := "帮我看看 `/Users/example/Library/Application Support/SomeLongEnglishAppName/config.json` 的配置\n```go\nfunc main() { println(\"hello world\") }\n```"
	if got := DetectLanguage(sample); got != "Chinese" {
		t.Fatalf("expected Chinese, got %q", got)
	}
	if got := DetectLanguage("私はGo言語でCLIツールを作っています"); got != "Japanese" {
		t.Fatalf("expected Japanese, got %q", got)
	}
	if got := DetectLanguage("저는 Go 언어로 CLI 도구를 만듭니다"); got != "Korean" {
		t.Fatalf("expected Korean, got %q", got)
	}
	if got := DetectLanguage("Please help me refactor this Go package"); got != "" {
		t.Fatalf("expected empty for English, got %q", got)
	}
	if got := DominantLanguage([]string{"用户喜欢Go", "用户在北京工作", "User likes tea"}); got != "Chinese" {
		t.Fatalf("expected Chinese majority, got %q", got)
	}
}

func TestRewriteBudgetAnd30MinCircuitBreaker(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.QueryRewriting = true

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	slow := true
	fl := &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(ctx context.Context, req llm.Request) (*llm.Response, error) {
			if slow {
				<-ctx.Done()
				return nil, ctx.Err()
			}
			return &llm.Response{Text: "User's name is"}, nil
		},
	}

	now := time.Date(2026, 6, 1, 10, 0, 0, 0, time.UTC)
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()
	svc.LLM = fl
	svc.RewriteBudget = 15 * time.Millisecond
	svc.rewrite.nowFn = func() time.Time { return now }

	if _, err := svc.Create(ctx, store.CreateInput{Content: "User's name is Alex"}); err != nil {
		t.Fatal(err)
	}

	// 3 consecutive overruns open the 30m circuit breaker.
	for i := range 3 {
		q, ok := svc.RewriteQuery(ctx, "我叫什么")
		if ok || q != "我叫什么" {
			t.Fatalf("call %d expected fallback to original query, got %q ok=%v", i, q, ok)
		}
	}
	if len(fl.calls) != 3 {
		t.Fatalf("expected 3 LLM calls, got %d", len(fl.calls))
	}

	// 4th call during the 30m rest window MUST NOT call LLM at all.
	now = now.Add(10 * time.Minute)
	if _, ok := svc.RewriteQuery(ctx, "我叫什么"); ok || len(fl.calls) != 3 {
		t.Fatalf("expected circuit breaker to skip LLM during rest window, calls=%d", len(fl.calls))
	}

	// After 30m rest expires and model responds within budget, rewrite succeeds and clears streak.
	now = now.Add(25 * time.Minute)
	slow = false
	sr, err := svc.Search(ctx, SearchRequest{Query: "我叫什么", Threshold: 0.5, Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if sr.RewrittenQuery != "User's name is" || sr.OriginalQuery != "我叫什么" {
		t.Fatalf("expected rewritten query after rest recovery, got %+v", sr)
	}
}

func TestRetrieveFormatsChronologyAndProjectIsolation(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.QueryRewriting = false

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	_, _ = svc.Create(ctx, store.CreateInput{
		Content:   "tea-memory uses zero-CGO SQLite",
		ProjectID: "tea-memory",
		Metadata: store.MemoryMetadata{
			Source:     "auto",
			Durability: "permanent",
			Tags:       []string{"architecture"},
			OriginAnchors: []store.OriginAnchor{
				{MessageID: "m1", SentAt: "2026-05-01T12:00:00Z", TimeZone: "Asia/Shanghai"},
			},
		},
	})
	_, _ = svc.Create(ctx, store.CreateInput{
		Content:   "sibling-repo uses Postgres",
		ProjectID: "other-repo",
		Metadata:  store.MemoryMetadata{Source: "auto", Durability: "temporary"},
	})

	th := 0.5
	rr, err := svc.Retrieve(ctx, RetrieveRequest{
		Message:   "database setup",
		ProjectID: "tea-memory",
		Limit:     5,
		Threshold: &th,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(rr.UsedMemories) != 2 || rr.UsedMemories[0].ProjectID != "tea-memory" {
		t.Fatalf("expected tea-memory ranked first, got %+v", rr.UsedMemories)
	}
	for _, want := range []string{
		"## Relevant Memories",
		"(this project)",
		"(from another project: other-repo)",
		"never apply it to this project",
		"Asia/Shanghai",
		"(temporary)",
		"tea-memory search",
	} {
		if !strings.Contains(rr.Context, want) {
			t.Fatalf("expected %q in formatted retrieve context:\n%s", want, rr.Context)
		}
	}
}

func TestExtractTwoStageDedupDeleteCleanupAndAnchors(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	// Pre-populate: one existing permanent fact (to test dedup), one fact to forget, one outdated temp fact.
	existingPerm, _ := svc.Create(ctx, store.CreateInput{
		Content:   "用户偏好使用 Go 语言",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Source: "manual", Durability: "permanent"},
	})
	toForget, _ := svc.Create(ctx, store.CreateInput{
		Content:   "用户以前住在上海",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Source: "manual", Durability: "permanent"},
	})
	oldTemp, _ := svc.Create(ctx, store.CreateInput{
		Content:   "用户明天要准备演示",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Source: "auto", Durability: "temporary"},
	})

	fl := &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, req llm.Request) (*llm.Response, error) {
			switch {
			case strings.Contains(req.System, "memory management assistant"):
				// Verify language locking hint was injected for Chinese user text.
				if !strings.Contains(req.System, "LANGUAGE: The user writes in Chinese.") {
					t.Errorf("expected Chinese language lock hint in system prompt")
				}
				return &llm.Response{Text: `[
					{"operation": "delete", "content": "用户住在上海"},
					{"operation": "add", "content": "用户喜欢写 Go 代码", "durability": "permanent"},
					{"operation": "add", "content": "用户负责维护 tea-memory 项目，令牌 ` + "sk-" + `abcdefghijklmnopqrstuvwxyz123456", "durability": "permanent"}
				]`}, nil
			case strings.Contains(req.Prompt, "Which memories should be deleted"):
				// Find the index of toForget dynamically in the numbered list.
				for _, line := range strings.Split(req.Prompt, "\n") {
					if strings.Contains(line, toForget.Memory.Content) {
						idx := strings.SplitN(line, ".", 2)[0]
						return &llm.Response{Text: "[" + idx + "]"}, nil
					}
				}
				return &llm.Response{Text: "[]"}, nil
			case strings.Contains(req.Prompt, "Is the new memory essentially a duplicate"):
				if strings.Contains(req.Prompt, "用户喜欢写 Go 代码") {
					return &llm.Response{Text: `{"isDuplicate": true, "reason": "same preference", "duplicateOf": 1}`}, nil
				}
				return &llm.Response{Text: `{"isDuplicate": false}`}, nil
			case strings.Contains(req.System, "memory cleanup assistant"):
				// Also include a spoofed non-candidate ID to verify allowlist enforcement.
				return &llm.Response{Text: `["` + oldTemp.Memory.ID + `", "` + existingPerm.Memory.ID + `"]`}, nil
			default:
				return &llm.Response{Text: "[]"}, nil
			}
		},
	}
	svc.LLM = fl

	res, err := svc.Extract(ctx, ExtractRequest{
		ProjectID: "tea-memory",
		ThreadID:  "t1",
		MessageID: "m2",
		TimeZone:  "Asia/Shanghai",
		Messages: []TurnMessage{
			{Role: "user", ID: "m1", Content: "请忘记我以前住在上海。我平时用 Go 开发 tea-memory，昨天的演示已经结束了。", SentAt: "2026-05-10T09:00:00Z", TimeZone: "Asia/Shanghai"},
			{Role: "assistant", ID: "m2", Content: "好的，我记住了。"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Language != "Chinese" {
		t.Fatalf("expected Language=Chinese, got %q", res.Language)
	}
	// Only the genuinely new memory should be created (duplicate Go preference skipped), and secret redacted.
	if len(res.Created) != 1 {
		t.Fatalf("expected 1 created memory after dedup, got %+v", res.Created)
	}
	if strings.Contains(res.Created[0].Content, "sk-abcdef") || !strings.Contains(res.Created[0].Content, "[REDACTED]") {
		t.Fatalf("expected secret redaction on extracted memory: %q", res.Created[0].Content)
	}
	createdMem, err := svc.Get(ctx, res.Created[0].ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(createdMem.Metadata.OriginAnchors) != 1 || createdMem.Metadata.OriginAnchors[0].MessageID != "m1" || createdMem.Metadata.OriginAnchors[0].TimeZone != "Asia/Shanghai" {
		t.Fatalf("expected originAnchors preserved, got %+v", createdMem.Metadata.OriginAnchors)
	}
	// toForget and oldTemp deleted; existingPerm MUST survive (allowlist prevents cleanup deleting permanent memory)
	// and existingPerm's accessCount must still be 0 (dedup probes must not bump accessCount).
	if len(res.Deleted) != 2 {
		t.Fatalf("expected 2 deleted (1 forget + 1 temp cleanup), got %+v", res.Deleted)
	}
	permAfter, err := svc.Get(ctx, existingPerm.Memory.ID)
	if err != nil {
		t.Fatalf("permanent memory should not be deleted by cleanup: %v", err)
	}
	if permAfter.Metadata.AccessCount != 0 {
		t.Fatalf("extraction dedup probes must not bump accessCount, got %d", permAfter.Metadata.AccessCount)
	}
}

func TestExtractProjectIsolationAndStrictJSONParsing(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	// Seed memories belonging to repo-a (permanent + temporary).
	repoAPerm, _ := svc.Create(ctx, store.CreateInput{
		Content:   "Uses PostgreSQL 16",
		ProjectID: "repo-a",
		Metadata:  store.MemoryMetadata{Source: "manual", Durability: "permanent"},
	})
	repoATemp, _ := svc.Create(ctx, store.CreateInput{
		Content:   "Preparing release checklist tomorrow",
		ProjectID: "repo-a",
		Metadata:  store.MemoryMetadata{Source: "auto", Durability: "temporary"},
	})

	// Plain-text refusal/chatter prose MUST NOT be stored as a permanent memory.
	if ops := parseExtractionOps("There is nothing worth remembering from this conversation."); len(ops) != 0 {
		t.Fatalf("expected 0 ops on plain prose, got %+v", ops)
	}
	// Balanced JSON extraction ignores stray brackets in surrounding prose.
	ops := parseExtractionOps("Note [1]: here is the result:\n```json\n[{\"operation\":\"add\",\"content\":\"Uses Go\",\"durability\":\"permanent\"}]\n```")
	if len(ops) != 1 || ops[0].Content != "Uses Go" {
		t.Fatalf("expected balanced JSON array parsed despite stray [1], got %+v", ops)
	}

	// Extraction running in repo-b MUST NOT delete or dedup against repo-a memories.
	fl := &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, req llm.Request) (*llm.Response, error) {
			switch {
			case strings.Contains(req.System, "memory management assistant"):
				return &llm.Response{Text: `[
					{"operation": "delete", "content": "PostgreSQL 16"},
					{"operation": "add", "content": "Uses PostgreSQL 16", "durability": "permanent"}
				]`}, nil
			case strings.Contains(req.Prompt, "Which memories should be deleted"):
				return &llm.Response{Text: "[1]"}, nil
			case strings.Contains(req.Prompt, "Is the new memory essentially a duplicate"):
				return &llm.Response{Text: `{"isDuplicate": true}`}, nil
			case strings.Contains(req.System, "memory cleanup assistant"):
				return &llm.Response{Text: `["` + repoATemp.Memory.ID + `"]`}, nil
			default:
				return &llm.Response{Text: "[]"}, nil
			}
		},
	}
	svc.LLM = fl

	res, err := svc.Extract(ctx, ExtractRequest{
		ProjectID: "repo-b",
		Messages: []TurnMessage{
			{Role: "user", ID: "m1", Content: "Forget Postgres 16; repo-b also uses PostgreSQL 16 and the release is done.", SentAt: "2026-05-10T10:00:00Z", TimeZone: "UTC"},
			{Role: "assistant", ID: "m2", Content: "Got it."},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Both repo-a memories MUST remain untouched, and repo-b's new fact MUST be added (not false-deduped against repo-a).
	if _, err := svc.Get(ctx, repoAPerm.Memory.ID); err != nil {
		t.Fatalf("repo-a permanent memory was deleted from repo-b turn: %v", err)
	}
	if _, err := svc.Get(ctx, repoATemp.Memory.ID); err != nil {
		t.Fatalf("repo-a temporary memory was cleaned up from repo-b turn: %v", err)
	}
	if len(res.Created) != 1 || res.Created[0].Content != "Uses PostgreSQL 16" {
		t.Fatalf("expected repo-b memory created without cross-project false dedup, got %+v", res.Created)
	}
	if len(res.Deleted) != 0 {
		t.Fatalf("expected 0 deletions across projects, got %+v", res.Deleted)
	}
}

func TestFormatMemoriesForContextEnforcesWorkspacePrecedence(t *testing.T) {
	same := true
	text := FormatMemoriesForContext([]store.ScoredMemory{
		{
			Memory: store.Memory{
				ID:        "m1",
				Content:   "Prefer zero-CGO Go CLIs",
				ProjectID: "tea-memory",
				CreatedAt: "2026-05-01T10:00:00Z",
				Metadata:  store.MemoryMetadata{Durability: "permanent"},
			},
			Score:       0.92,
			ProjectSame: &same,
		},
	}, "tea-memory")
	for _, want := range []string{
		"## Relevant Memories",
		"conflicts with current workspace code, tests, or repository instructions",
		"trust the current files over the memory",
		"NOT your complete memory",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("FormatMemoriesForContext missing %q:\n%s", want, text)
		}
	}
}

func TestExtractProjectAliasesCompatibilityAndIsolation(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.QueryRewriting = false
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	// Seed legacy basename memories for this repo plus an unrelated repo memory.
	legacyDup, _ := svc.Create(ctx, store.CreateInput{
		Content:   "Uses Go 1.26 with zero CGO",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Source: "manual", Durability: "permanent"},
	})
	legacyForget, _ := svc.Create(ctx, store.CreateInput{
		Content:   "Old Jenkins pipeline URL",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Source: "manual", Durability: "permanent"},
	})
	legacyTemp, _ := svc.Create(ctx, store.CreateInput{
		Content:   "Temporary migration note for v0.1",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Source: "auto", Durability: "temporary"},
	})
	otherRepo, _ := svc.Create(ctx, store.CreateInput{
		Content:   "Other repo Jenkins pipeline URL",
		ProjectID: "other-repo",
		Metadata:  store.MemoryMetadata{Source: "manual", Durability: "permanent"},
	})

	svc.LLM = &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, req llm.Request) (*llm.Response, error) {
			switch {
			case strings.Contains(req.System, "memory management assistant"):
				return &llm.Response{Text: `[
					{"operation": "delete", "content": "Jenkins pipeline"},
					{"operation": "add", "content": "Uses Go 1.26 with zero CGO", "durability": "permanent"},
					{"operation": "add", "content": "Uses SQLite WAL mode", "durability": "permanent"}
				]`}, nil
			case strings.Contains(req.Prompt, "Which memories should be deleted"):
				// Candidate list must contain legacyForget (scoped via alias) and never otherRepo.
				if strings.Contains(req.Prompt, "Other repo Jenkins") {
					t.Errorf("delete prompt leaked unrelated repo memory:\n%s", req.Prompt)
				}
				for idx, line := range strings.Split(req.Prompt, "\n") {
					if strings.Contains(line, "Old Jenkins pipeline URL") {
						parts := strings.SplitN(strings.TrimSpace(line), ".", 2)
						if len(parts) == 2 {
							return &llm.Response{Text: "[" + parts[0] + "]"}, nil
						}
					}
					_ = idx
				}
				return &llm.Response{Text: "[]"}, nil
			case strings.Contains(req.Prompt, "Is the new memory essentially a duplicate"):
				if strings.Contains(req.Prompt, "New memory to add ([project:github.com/futuretea/tea-memory]): \"Uses Go 1.26 with zero CGO\"") &&
					strings.Contains(req.Prompt, legacyDup.Memory.Content) {
					return &llm.Response{Text: `{"isDuplicate": true}`}, nil
				}
				return &llm.Response{Text: `{"isDuplicate": false}`}, nil
			case strings.Contains(req.System, "memory cleanup assistant"):
				return &llm.Response{Text: `["` + legacyTemp.Memory.ID + `", "` + otherRepo.Memory.ID + `"]`}, nil
			default:
				return &llm.Response{Text: "[]"}, nil
			}
		},
	}

	res, err := svc.Extract(ctx, ExtractRequest{
		ProjectID:      "github.com/futuretea/tea-memory",
		ProjectAliases: []string{"tea-memory"},
		Messages: []TurnMessage{
			{Role: "user", ID: "u1", Content: "Forget the Jenkins URL; we use Go 1.26 zero CGO and SQLite WAL; v0.1 migration is finished.", SentAt: "2026-05-10T10:00:00Z", TimeZone: "UTC"},
			{Role: "assistant", ID: "a1", Content: "Understood."},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// 1. Legacy duplicate prevented duplicate creation; genuinely new fact persisted under canonical ProjectID.
	if len(res.Created) != 1 || res.Created[0].Content != "Uses SQLite WAL mode" {
		t.Fatalf("expected only new SQLite WAL memory created (legacy dup skipped), got %+v", res.Created)
	}
	createdMem, err := svc.Get(ctx, res.Created[0].ID)
	if err != nil || createdMem.ProjectID != "github.com/futuretea/tea-memory" {
		t.Fatalf("expected newly extracted memory to use canonical projectId, got %+v err=%v", createdMem, err)
	}

	// 2. Legacy explicit-forget and temporary memories were deleted; legacyDup and otherRepo survived untouched.
	if _, err := svc.Get(ctx, legacyForget.Memory.ID); err == nil {
		t.Fatal("expected legacy project memory to be deleted by explicit forget")
	}
	if _, err := svc.Get(ctx, legacyTemp.Memory.ID); err == nil {
		t.Fatal("expected legacy temporary memory to be cleaned up")
	}
	if _, err := svc.Get(ctx, legacyDup.Memory.ID); err != nil {
		t.Fatalf("legacy surviving memory should remain: %v", err)
	}
	if _, err := svc.Get(ctx, otherRepo.Memory.ID); err != nil {
		t.Fatalf("unrelated repo memory must remain isolated: %v", err)
	}
}
