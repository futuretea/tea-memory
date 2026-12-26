package memory

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/store"
)

type evalCorpus struct {
	Memories []evalMemory `json:"memories"`
	Queries  []evalQuery  `json:"queries"`
}

type evalMemory struct {
	Key       string   `json:"key"`
	ProjectID string   `json:"projectId"`
	Tags      []string `json:"tags"`
	Content   string   `json:"content"`
}

type evalQuery struct {
	ID        string   `json:"id"`
	Category  string   `json:"category"`
	Query     string   `json:"query"`
	ProjectID string   `json:"projectId"`
	Expected  []string `json:"expected"`
}

type evalBucket struct {
	Total   int
	Hit1    int
	Hit3    int
	Hit5    int
	MRRSum5 float64
}

func loadEvalCorpus(t testing.TB, relPath string) evalCorpus {
	t.Helper()
	raw, err := os.ReadFile(relPath)
	if err != nil {
		t.Fatalf("read eval corpus %s: %v", relPath, err)
	}
	var c evalCorpus
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatalf("parse eval corpus: %v", err)
	}
	if len(c.Memories) == 0 || len(c.Queries) == 0 {
		t.Fatalf("eval corpus is empty")
	}
	return c
}

func TestRetrievalEvalLexicalBaseline(t *testing.T) {
	corpus := loadEvalCorpus(t, filepath.Join("testdata", "retrieval_eval.json"))
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.EmbeddingModel = "disabled"
	cfg.Memory.QueryRewriting = false

	svc := NewService(db, func() *config.Config { return cfg }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer svc.Close()

	idToKey := make(map[string]string, len(corpus.Memories))
	for _, m := range corpus.Memories {
		res, err := svc.Create(ctx, store.CreateInput{
			Content:   m.Content,
			ProjectID: m.ProjectID,
			Metadata:  store.MemoryMetadata{Tags: m.Tags, Source: "manual", Durability: "permanent"},
		})
		if err != nil {
			t.Fatalf("seed memory %s: %v", m.Key, err)
		}
		idToKey[res.Memory.ID] = m.Key
	}
	// Give the corpus a single timestamp so ties follow fixture order, not seed speed.
	if err := db.WriteTx(ctx, func(tx *store.Tx) error {
		_, err := tx.ExecContext(ctx, `UPDATE memories SET created_at = '2026-01-01T00:00:00.000Z'`)
		return err
	}); err != nil {
		t.Fatal(err)
	}

	overall := evalBucket{}
	byCat := map[string]*evalBucket{}
	recordAccess := false
	rewrite := false
	for _, q := range corpus.Queries {
		sr, err := svc.Search(ctx, SearchRequest{
			Query:        q.Query,
			ProjectID:    q.ProjectID,
			Limit:        5,
			Threshold:    0,
			RecordAccess: &recordAccess,
			RewriteQuery: &rewrite,
		})
		if err != nil {
			t.Fatalf("query %s failed: %v", q.ID, err)
		}
		rank := 0
		gotKeys := make([]string, 0, len(sr.Results))
		for i, r := range sr.Results {
			k := idToKey[r.ID]
			gotKeys = append(gotKeys, k)
			if rank == 0 && slices.Contains(q.Expected, k) {
				rank = i + 1
			}
		}
		b := byCat[q.Category]
		if b == nil {
			b = &evalBucket{}
			byCat[q.Category] = b
		}
		for _, target := range []*evalBucket{&overall, b} {
			target.Total++
			if rank == 1 {
				target.Hit1++
			}
			if rank > 0 && rank <= 3 {
				target.Hit3++
			}
			if rank > 0 && rank <= 5 {
				target.Hit5++
				target.MRRSum5 += 1.0 / float64(rank)
			}
		}
		if rank != 1 {
			t.Logf("[lexical miss@1] %s (%s) rank=%d query=%q want=%v got=%v", q.ID, q.Category, rank, q.Query, q.Expected, gotKeys)
		}
	}

	t.Logf("LEXICAL OVERALL (n=%d): R@1=%.3f (%d/%d) R@3=%.3f (%d/%d) R@5=%.3f (%d/%d) MRR@5=%.3f",
		overall.Total,
		float64(overall.Hit1)/float64(overall.Total), overall.Hit1, overall.Total,
		float64(overall.Hit3)/float64(overall.Total), overall.Hit3, overall.Total,
		float64(overall.Hit5)/float64(overall.Total), overall.Hit5, overall.Total,
		overall.MRRSum5/float64(overall.Total),
	)
	for _, cat := range []string{"en-semantic", "zh-semantic", "zh-en-mixed", "code-ident", "project-scope"} {
		if b := byCat[cat]; b != nil {
			t.Logf("  %-14s (n=%d): R@1=%.3f R@3=%.3f R@5=%.3f MRR@5=%.3f",
				cat, b.Total,
				float64(b.Hit1)/float64(b.Total),
				float64(b.Hit3)/float64(b.Total),
				float64(b.Hit5)/float64(b.Total),
				b.MRRSum5/float64(b.Total),
			)
		}
	}

	if r1 := float64(overall.Hit1) / float64(overall.Total); r1 < 0.80 {
		t.Fatalf("lexical R@1 regression: got %.3f, want >= 0.800", r1)
	}
	if r5 := float64(overall.Hit5) / float64(overall.Total); r5 < 0.95 {
		t.Fatalf("lexical R@5 regression: got %.3f, want >= 0.950", r5)
	}
	if codeB := byCat["code-ident"]; codeB == nil || codeB.Hit1 != codeB.Total {
		t.Fatalf("code-ident lexical R@1 regression: got %+v", codeB)
	}
}

func TestHybridSearchFusesLexicalSignalsAndPreservesSemanticFloor(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.QueryRewriting = false

	// Simulate an embedding model where two SQLite errors have nearly identical
	// vectors (corrupt slightly closer in cosine than busy), while a pure semantic
	// hit has zero lexical overlap and an unrelated memory has negative cosine.
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "sim"},
		vecFn: func(text string) ([]float32, error) {
			switch {
			case text == "SQLite E_WAL_BUSY_5041":
				return []float32{1, 0, 0}, nil
			case text == "pure semantic query":
				return []float32{0, 1, 0}, nil
			case text == "Error E_WAL_CORRUPT_5099 checksum failed":
				return []float32{0.82, 0.57, 0}, nil
			case text == "Error E_WAL_BUSY_5041 busy_timeout expired":
				return []float32{0.78, 0.62, 0}, nil
			case text == "Unrelated negative cosine note":
				return []float32{-0.5, -0.5, 0.7}, nil
			case text == "Abstract architectural decision without shared keywords":
				return []float32{0, 0.6, 0.8}, nil
			default:
				return []float32{0, 0, 1}, nil
			}
		},
	}

	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	corrupt, _ := svc.Create(ctx, store.CreateInput{Content: "Error E_WAL_CORRUPT_5099 checksum failed"})
	busy, _ := svc.Create(ctx, store.CreateInput{Content: "Error E_WAL_BUSY_5041 busy_timeout expired"})
	_, _ = svc.Create(ctx, store.CreateInput{Content: "Unrelated negative cosine note"})
	semOnly, _ := svc.Create(ctx, store.CreateInput{Content: "Abstract architectural decision without shared keywords"})
	// Insert one unvectorized memory directly into store to test lexical rescue before backfill completes.
	unvec, err := db.CreateMemory(ctx, store.CreateInput{Content: "Pending WaitLockReleased daemon shutdown handler"}, nil)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Exact error code lexical signal breaks near-identical vector tie cleanly and caps displayed Score <= 1.0.
	rec := false
	sr, err := svc.Search(ctx, SearchRequest{Query: "SQLite E_WAL_BUSY_5041", Threshold: 0.1, Limit: 5, RecordAccess: &rec})
	if err != nil || sr.ByWords || len(sr.Results) < 2 {
		t.Fatalf("unexpected hybrid search result: %+v err=%v", sr, err)
	}
	if sr.Results[0].ID != busy.Memory.ID || sr.Results[1].ID != corrupt.Memory.ID {
		t.Fatalf("expected busy (%s) ranked ahead of corrupt (%s), got %+v", busy.Memory.ID, corrupt.Memory.ID, sr.Results)
	}
	for _, r := range sr.Results {
		if r.Score > 1.0 {
			t.Fatalf("displayed score exceeded 1.0 cap: %+v", r)
		}
	}

	// 2. Pure semantic match with zero lexical overlap preserves exact cosine score and filters negative cosine at Threshold=0.
	srSem, err := svc.Search(ctx, SearchRequest{Query: "pure semantic query", Threshold: 0.5, Limit: 5, RecordAccess: &rec})
	if err != nil || srSem.ByWords {
		t.Fatalf("unexpected semantic search: %+v err=%v", srSem, err)
	}
	foundSem := false
	for _, r := range srSem.Results {
		if r.ID == semOnly.Memory.ID {
			foundSem = true
			if r.Score < 0.59 || r.Score > 0.61 {
				t.Fatalf("pure semantic match score altered: got %.4f want ~0.60", r.Score)
			}
		}
	}
	if !foundSem {
		t.Fatalf("pure semantic match dropped under hybrid search: %+v", srSem.Results)
	}

	srNeg, err := svc.Search(ctx, SearchRequest{Query: "SQLite E_WAL_BUSY_5041", Threshold: 0, Limit: 10, RecordAccess: &rec})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range srNeg.Results {
		if r.Content == "Unrelated negative cosine note" {
			t.Fatalf("negative-cosine zero-lexical memory leaked past Threshold=0: %+v", r)
		}
	}

	// 3. Unvectorized memory matching camelCase split ("lock released" -> WaitLockReleased) is rescued before backfill.
	srRescue, err := svc.Search(ctx, SearchRequest{Query: "lock released daemon", Threshold: 0.1, Limit: 5, RecordAccess: &rec})
	if err != nil {
		t.Fatal(err)
	}
	rescued := false
	for _, r := range srRescue.Results {
		if r.ID == unvec.ID {
			rescued = true
		}
	}
	if !rescued {
		t.Fatalf("expected unvectorized WaitLockReleased memory rescued via camelCase lexical signal, got %+v", srRescue.Results)
	}
}

func TestRewriteModelsAndTimeoutLatencyQualityMatrix(t *testing.T) {
	// Deterministic latency & retrieval-quality benchmark comparing:
	// 1. Default direct local vector recall (queryRewriting=false)
	// 2. Dedicated fast rewriteModel within rewriteTimeoutMs
	// 3. Slow fallback llmModel under tight timeout (timeout fallback + 3-hit circuit breaker)
	// 4. Slow fallback llmModel under enlarged rewriteTimeoutMs
	type pair struct {
		key     string
		memory  string
		query   string
		rewrote string
		memVec  []float32
		rawVec  []float32 // weaker cross-lingual vector before rewrite
		rewVec  []float32 // aligned English attribute vector after rewrite
	}
	cases := []pair{
		{key: "name", memory: "User's name is Alex Chen", query: "我叫什么名字", rewrote: "User's name is", memVec: []float32{1, 0, 0, 0, 0, 0}, rawVec: []float32{0.55, 0.83, 0, 0, 0, 0}, rewVec: []float32{0.99, 0.10, 0, 0, 0, 0}},
		{key: "lang", memory: "User prefers Go without CGO", query: "平时写工具偏爱啥语言", rewrote: "User prefers Go programming language", memVec: []float32{0, 1, 0, 0, 0, 0}, rawVec: []float32{0.82, 0.57, 0, 0, 0, 0}, rewVec: []float32{0.10, 0.99, 0, 0, 0, 0}},
		{key: "city", memory: "User lives in Hangzhou", query: "我现在住哪座城市", rewrote: "User lives in location city", memVec: []float32{0, 0, 1, 0, 0, 0}, rawVec: []float32{0, 0.83, 0.55, 0, 0, 0}, rewVec: []float32{0, 0.10, 0.99, 0, 0, 0}},
		{key: "db", memory: "Project uses SQLite WAL mode", query: "数据落盘选的什么库", rewrote: "Project database storage SQLite WAL", memVec: []float32{0, 0, 0, 1, 0, 0}, rawVec: []float32{0, 0, 0.82, 0.57, 0, 0}, rewVec: []float32{0, 0, 0.10, 0.99, 0, 0}},
		{key: "auth", memory: "Loopback daemon requires 0600 bearer token", query: "本地服务怎么鉴权的", rewrote: "daemon authentication bearer token", memVec: []float32{0, 0, 0, 0, 1, 0}, rawVec: []float32{0, 0, 0, 0.83, 0.55, 0}, rewVec: []float32{0, 0, 0, 0.10, 0.99, 0}},
		{key: "test", memory: "Always run make ci before release", query: "发版前必须跑啥检查", rewrote: "release verification make ci tests", memVec: []float32{0, 0, 0, 0, 0, 1}, rawVec: []float32{0.82, 0, 0, 0, 0, 0.57}, rewVec: []float32{0.10, 0, 0, 0, 0, 0.99}},
	}

	vecByText := map[string][]float32{}
	rewriteByQuery := map[string]string{}
	for _, c := range cases {
		vecByText[c.memory] = c.memVec
		vecByText[c.query] = c.rawVec
		vecByText[c.rewrote] = c.rewVec
		rewriteByQuery[c.query] = c.rewrote
	}

	type scenario struct {
		name           string
		queryRewriting bool
		rewriteModel   string
		timeoutMs      int
		fastDelay      time.Duration
		slowDelay      time.Duration
		wantR1Min      float64
		wantR3Min      float64
		wantRewrites   int
		wantLLMCalls   int
	}
	scenarios := []scenario{
		{
			name:           "default-no-rewrite",
			queryRewriting: false,
			rewriteModel:   "",
			timeoutMs:      3000,
			fastDelay:      10 * time.Millisecond,
			slowDelay:      60 * time.Millisecond,
			wantR1Min:      0.0,
			wantR3Min:      1.0,
			wantRewrites:   0,
			wantLLMCalls:   0,
		},
		{
			name:           "dedicated-fast-rewrite",
			queryRewriting: true,
			rewriteModel:   "google:fast-rewrite",
			timeoutMs:      80,
			fastDelay:      10 * time.Millisecond,
			slowDelay:      60 * time.Millisecond,
			wantR1Min:      1.0,
			wantR3Min:      1.0,
			wantRewrites:   len(cases),
			wantLLMCalls:   len(cases),
		},
		{
			name:           "slow-llm-tight-timeout-fallback-and-breaker",
			queryRewriting: true,
			rewriteModel:   "",
			timeoutMs:      20,
			fastDelay:      10 * time.Millisecond,
			slowDelay:      60 * time.Millisecond,
			wantR1Min:      0.0,
			wantR3Min:      1.0, // fallback vector recall preserves 100% R@3
			wantRewrites:   0,
			wantLLMCalls:   3, // 3 overruns open 30m circuit breaker; remaining 3 skip LLM
		},
		{
			name:           "slow-llm-enlarged-timeout",
			queryRewriting: true,
			rewriteModel:   "",
			timeoutMs:      150,
			fastDelay:      10 * time.Millisecond,
			slowDelay:      60 * time.Millisecond,
			wantR1Min:      1.0,
			wantR3Min:      1.0,
			wantRewrites:   len(cases),
			wantLLMCalls:   len(cases),
		},
	}

	ctx := context.Background()
	for _, sc := range scenarios {
		db := openTestDB(t)
		cfg := config.Default(t.TempDir())
		cfg.Memory.LLMModel = "openai:slow-llm"
		cfg.Memory.QueryRewriting = sc.queryRewriting
		cfg.Memory.RewriteModel = sc.rewriteModel
		cfg.Memory.RewriteTimeoutMs = sc.timeoutMs

		emb := &fakeEmbedder{
			provider: &embeddings.Provider{Type: "local", Model: "sim6"},
			vecFn: func(text string) ([]float32, error) {
				if v, ok := vecByText[text]; ok {
					return v, nil
				}
				return []float32{0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, nil
			},
		}
		fl := &fakeLLM{
			model: "openai:slow-llm",
			fn: func(ctx context.Context, req llm.Request) (*llm.Response, error) {
				delay := sc.slowDelay
				if req.Model == "google:fast-rewrite" {
					delay = sc.fastDelay
				}
				timer := time.NewTimer(delay)
				defer timer.Stop()
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-timer.C:
				}
				for q, rw := range rewriteByQuery {
					if strings.Contains(req.Prompt, q) {
						return &llm.Response{Text: rw}, nil
					}
				}
				return &llm.Response{Text: req.Prompt}, nil
			},
		}

		svc := NewService(db, func() *config.Config { return cfg }, emb)
		svc.LLM = fl
		idToKey := make(map[string]string, len(cases))
		for _, c := range cases {
			cr, err := svc.Create(ctx, store.CreateInput{Content: c.memory})
			if err != nil {
				t.Fatal(err)
			}
			idToKey[cr.Memory.ID] = c.key
		}

		latencies := make([]time.Duration, 0, len(cases))
		hit1, hit3, rewrites := 0, 0, 0
		mrrSum := 0.0
		rec := false
		for _, c := range cases {
			start := time.Now()
			sr, err := svc.Search(ctx, SearchRequest{Query: c.query, Limit: 3, Threshold: 0.1, RecordAccess: &rec})
			elapsed := time.Since(start)
			if err != nil || sr.ByWords {
				t.Fatalf("%s query %s failed: sr=%+v err=%v", sc.name, c.key, sr, err)
			}
			latencies = append(latencies, elapsed)
			if sr.RewrittenQuery != "" {
				rewrites++
			}
			for i, r := range sr.Results {
				if idToKey[r.ID] == c.key {
					if i == 0 {
						hit1++
					}
					if i < 3 {
						hit3++
					}
					mrrSum += 1.0 / float64(i+1)
					break
				}
			}
		}
		svc.Close()

		slices.Sort(latencies)
		p50 := latencies[len(latencies)/2]
		p95 := latencies[len(latencies)-1]
		r1 := float64(hit1) / float64(len(cases))
		r3 := float64(hit3) / float64(len(cases))
		mrr := mrrSum / float64(len(cases))
		t.Logf("MATRIX %-44s R@1=%.2f R@3=%.2f MRR@3=%.2f rewrites=%d/%d llmCalls=%d p50=%v max=%v",
			sc.name, r1, r3, mrr, rewrites, len(cases), len(fl.calls), p50.Round(time.Millisecond), p95.Round(time.Millisecond))

		if r1 < sc.wantR1Min {
			t.Fatalf("%s R@1=%.2f < want %.2f", sc.name, r1, sc.wantR1Min)
		}
		if r3 < sc.wantR3Min {
			t.Fatalf("%s R@3=%.2f < want %.2f", sc.name, r3, sc.wantR3Min)
		}
		if rewrites != sc.wantRewrites {
			t.Fatalf("%s rewrites=%d want %d", sc.name, rewrites, sc.wantRewrites)
		}
		if len(fl.calls) != sc.wantLLMCalls {
			t.Fatalf("%s llmCalls=%d want %d", sc.name, len(fl.calls), sc.wantLLMCalls)
		}
	}
}
