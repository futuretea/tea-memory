package memory

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

type fakeEmbedder struct {
	provider *embeddings.Provider
	err      error
	vecFn    func(text string) ([]float32, error)
}

func (f *fakeEmbedder) Resolve() (*embeddings.Provider, error) {
	if f.err != nil {
		return nil, f.err
	}
	if f.provider == nil {
		return nil, embeddings.ErrNoProvider
	}
	return f.provider, nil
}

func (f *fakeEmbedder) Embed(ctx context.Context, text string) ([]float32, string, error) {
	p, err := f.Resolve()
	if err != nil {
		return nil, "", err
	}
	v, err := f.EmbedWith(ctx, p, text)
	if err != nil {
		return nil, "", err
	}
	return v, p.Type + ":" + p.Model, nil
}

func (f *fakeEmbedder) EmbedWith(_ context.Context, _ *embeddings.Provider, text string) ([]float32, error) {
	if f.err != nil {
		return nil, f.err
	}
	return f.vecFn(text)
}

func openTestDB(t *testing.T) *store.DB {
	t.Helper()
	db, err := store.Open(filepath.Join(t.TempDir(), "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestVectorSearchProjectBoostAndAccessCount(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn: func(text string) ([]float32, error) {
			if strings.Contains(strings.ToLower(text), "go") {
				return []float32{0.9, 0.1}, nil
			}
			return []float32{0.1, 0.9}, nil
		},
	}
	svc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, emb)
	defer svc.Close()

	resA, err := svc.Create(ctx, store.CreateInput{
		Content:   "Go backend uses SQLite",
		ProjectID: "repo-a",
		AgentID:   "tea",
	})
	if err != nil || !resA.VectorStored {
		t.Fatalf("create A failed: %+v %v", resA, err)
	}
	resB, err := svc.Create(ctx, store.CreateInput{
		Content:   "Go backend uses Postgres",
		ProjectID: "repo-b",
		AgentID:   "tea",
	})
	if err != nil || !resB.VectorStored {
		t.Fatalf("create B failed: %+v %v", resB, err)
	}

	sr, err := svc.Search(ctx, SearchRequest{
		Query:     "Go database",
		ProjectID: "repo-b",
		AgentID:   "tea",
		Threshold: 0.5,
		Limit:     5,
	})
	if err != nil {
		t.Fatal(err)
	}
	if sr.ByWords || len(sr.Results) != 2 {
		t.Fatalf("unexpected search result: %+v", sr)
	}
	if sr.Results[0].ID != resB.Memory.ID {
		t.Fatalf("expected repo-b ranked first, got %s", sr.Results[0].ProjectID)
	}
	if sr.Results[0].ProjectSame == nil || !*sr.Results[0].ProjectSame {
		t.Fatalf("expected ProjectSame=true for first result")
	}
	gotB, _ := svc.Get(ctx, resB.Memory.ID)
	if gotB.Metadata.AccessCount != 1 {
		t.Fatalf("expected access count incremented, got %d", gotB.Metadata.AccessCount)
	}
}

func TestZeroEmbedderLexicalFallbackCJKAndBackfill(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	svc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer svc.Close()

	cr, err := svc.Create(ctx, store.CreateInput{Content: "用户喜欢使用 Go 语言和极简终端界面"})
	if err != nil {
		t.Fatal(err)
	}
	if cr.VectorStored {
		t.Fatal("expected VectorStored=false without embedder")
	}

	sr, err := svc.Search(ctx, SearchRequest{Query: "终端界面偏好", Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !sr.ByWords || !sr.NoEmbeddingModel {
		t.Fatalf("expected lexical fallback + NoEmbeddingModel=true, got %+v", sr)
	}
	if len(sr.Results) != 1 || sr.Results[0].ID != cr.Memory.ID {
		t.Fatalf("expected CJK lexical hit, got %+v", sr.Results)
	}

	// Undownloaded local model also surfaces an explicit warning and notice flag.
	svc.Embedder = &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "all-MiniLM-L6-v2"},
		vecFn:    func(string) ([]float32, error) { return nil, embeddings.ErrModelNotDownloaded },
	}
	srNotDL, err := svc.Search(ctx, SearchRequest{Query: "终端界面偏好", Limit: 5})
	if err != nil || !srNotDL.ByWords || !srNotDL.NoEmbeddingModel || srNotDL.Warning == "" {
		t.Fatalf("expected explicit notice on undownloaded model, got %+v err=%v", srNotDL, err)
	}

	// Now attach a working embedder and backfill missing vectors.
	svc.Embedder = &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake-v2"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0, 0}, nil },
	}
	if filled := svc.FillVectors(ctx); filled != 1 {
		t.Fatalf("expected 1 vector backfilled, got %d", filled)
	}
	sr2, err := svc.Search(ctx, SearchRequest{Query: "anything", Threshold: 0.5, Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if sr2.ByWords || len(sr2.Results) != 1 {
		t.Fatalf("expected vector search after backfill, got %+v", sr2)
	}
}

func TestMixedDimensionsFallbackAndPartialRebuildPreservesOldVectors(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, emb)
	defer svc.Close()

	_, err := svc.Create(ctx, store.CreateInput{Content: "User works on distributed Kubernetes storage"})
	if err != nil {
		t.Fatal(err)
	}

	// Switch to 3-dim model and add a second memory -> DB now has mixed dimensions (2 and 3).
	emb.provider = &embeddings.Provider{Type: "local", Model: "dim3"}
	emb.vecFn = func(string) ([]float32, error) { return []float32{1, 0, 0}, nil }
	_, err = svc.Create(ctx, store.CreateInput{Content: "User maintains Go CLI tools"})
	if err != nil {
		t.Fatal(err)
	}

	// Mixed dimensions MUST trigger dim mismatch fallback rather than silently hiding rows.
	sr, err := svc.Search(ctx, SearchRequest{Query: "Kubernetes storage", Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !sr.ByWords || !strings.Contains(sr.Warning, "dimension mismatch") || len(sr.Results) != 1 {
		t.Fatalf("expected mixed dim mismatch fallback, got %+v", sr)
	}

	// Partial failure during rebuild must NOT wipe existing vectors or mark completed.
	emb.vecFn = func(text string) ([]float32, error) {
		if strings.Contains(text, "Kubernetes") {
			return nil, errors.New("upstream 429 rate limit")
		}
		return []float32{1, 0, 0}, nil
	}
	if err := svc.RebuildEmbeddings(ctx); err == nil {
		t.Fatal("expected partial rebuild failure to return error")
	}
	if p := svc.RebuildProgress(); p.Status != "error" {
		t.Fatalf("expected rebuild status=error, got %+v", p)
	}
	stAfterFail, _ := svc.Stats(ctx)
	if stAfterFail.WithVectors != 2 {
		t.Fatalf("partial rebuild failure wiped vectors: stats=%+v", stAfterFail)
	}

	// Full working rebuild succeeds and restores vector search.
	emb.vecFn = func(string) ([]float32, error) { return []float32{1, 0, 0}, nil }
	if err := svc.RebuildEmbeddings(ctx); err != nil {
		t.Fatal(err)
	}
	srAfter, err := svc.Search(ctx, SearchRequest{Query: "storage", Threshold: 0.5, Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if srAfter.ByWords || len(srAfter.Results) != 2 {
		t.Fatalf("expected vector search over all 2 memories after rebuild, got %+v", srAfter)
	}
}

func TestInMemoryDBDoesNotDeadlockAndConcurrentCloseIsRaceFree(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, emb)
	defer svc.Close()

	if _, err := svc.Create(ctx, store.CreateInput{Content: "In-memory SQLite vector search works"}); err != nil {
		t.Fatal(err)
	}
	// Previously deadlocked when embedCache held the sole :memory: pool connection.
	sr, err := svc.Search(ctx, SearchRequest{Query: "vector search", Threshold: 0.5, Limit: 5})
	if err != nil || sr.ByWords || len(sr.Results) != 1 {
		t.Fatalf("expected :memory: vector hit without deadlock, got %+v err=%v", sr, err)
	}

	// Verify concurrent triggerFillVectors + Close has zero WaitGroup race under -race.
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 50 {
			svc.triggerFillVectors()
		}
	}()
	svc.Close()
	<-done
}

func TestEmbedCacheTxErrorDoesNotPoisonPool(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)

	// Insert a row whose NULL memory_id passes the pre-tx COUNT/MIN/MAX query
	// and deterministically fails rows.Scan inside the snapshot transaction.
	_, err := db.SQL().ExecContext(ctx,
		`INSERT INTO memory_embeddings(memory_id, dims, embedding, updated_at) VALUES(NULL, 2, ?, '2026-01-01T00:00:00Z')`,
		store.EncodeVector([]float32{1, 0}),
	)
	if err != nil {
		t.Fatal(err)
	}

	var cache embedCache
	defer cache.close()
	if _, err := cache.load(ctx, db.SQL(), 2); err == nil {
		t.Fatal("expected scan error inside snapshot transaction")
	}

	// Repeated WriteTx calls exercise the returned connection and must never see
	// a lingering open transaction on the pool.
	for i := range 8 {
		if err := db.WriteTx(ctx, func(tx *store.Tx) error {
			_, e := tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id IS NULL`)
			return e
		}); err != nil {
			t.Fatalf("WriteTx #%d failed (possible poisoned pool connection): %v", i, err)
		}
	}

	// Subsequent normal writes and cache searches must recover cleanly.
	if _, err := db.CreateMemory(ctx, store.CreateInput{Content: "recovered"}, []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	cache.invalidate()
	hits, err := cache.search(ctx, db.SQL(), []float32{1, 0}, 0.5, 5)
	if err != nil || len(hits) != 1 {
		t.Fatalf("expected clean cache recovery after tx error, got hits=%+v err=%v", hits, err)
	}
}

func TestStartRebuildAsyncJobIDMutualExclusionAndPerJobCancel(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)

	// Missing embedder returns embeddings.ErrNoProvider synchronously without leaving rebuilding state.
	noEmbSvc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, nil)
	defer noEmbSvc.Close()
	if _, err := noEmbSvc.StartRebuild(); !errors.Is(err, embeddings.ErrNoProvider) {
		t.Fatalf("expected ErrNoProvider when Embedder is nil, got %v", err)
	}

	entered := make(chan struct{}, 4)
	release := make(chan struct{})
	var blockFirst bool
	blockFirst = true
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn: func(string) ([]float32, error) {
			if blockFirst {
				select {
				case entered <- struct{}{}:
				default:
				}
				<-release
			}
			return []float32{1, 0}, nil
		},
	}
	svc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, emb)
	defer svc.Close()

	blockFirst = false
	if _, err := svc.Create(ctx, store.CreateInput{Content: "Async rebuild memory"}); err != nil {
		t.Fatal(err)
	}
	blockFirst = true

	prog, err := svc.StartRebuild()
	if err != nil {
		t.Fatalf("StartRebuild failed: %v", err)
	}
	if prog.JobID == "" || prog.Status != "rebuilding" {
		t.Fatalf("expected non-empty JobID and status=rebuilding synchronously, got %+v", prog)
	}
	<-entered

	// Concurrent StartRebuild and StartSleepCycle must be rejected cleanly with sentinel errors.
	if _, err := svc.StartRebuild(); !errors.Is(err, ErrRebuildBusy) {
		t.Fatalf("expected ErrRebuildBusy on concurrent StartRebuild, got %v", err)
	}
	if _, err := svc.StartSleepCycle("manual"); !errors.Is(err, ErrSleepRebuilding) {
		t.Fatalf("expected ErrSleepRebuilding during active rebuild, got %v", err)
	}

	close(release)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		cur := svc.RebuildProgress()
		if cur.JobID == prog.JobID && cur.Status == "completed" {
			break
		}
		if cur.Status == "error" {
			t.Fatalf("unexpected rebuild error: %+v", cur)
		}
		time.Sleep(5 * time.Millisecond)
	}
	if cur := svc.RebuildProgress(); cur.JobID != prog.JobID || cur.Status != "completed" {
		t.Fatalf("expected rebuild job %s completed, got %+v", prog.JobID, cur)
	}

	// Verify per-job cancellation via caller ctx on RebuildEmbeddings does not poison a subsequent rebuild.
	blockFirst = true
	entered2 := make(chan struct{}, 2)
	release2 := make(chan struct{})
	emb.vecFn = func(string) ([]float32, error) {
		if blockFirst {
			select {
			case entered2 <- struct{}{}:
			default:
			}
			<-release2
		}
		return []float32{1, 0}, nil
	}
	cctx, cancel := context.WithCancel(ctx)
	doneCh := make(chan error, 1)
	go func() {
		doneCh <- svc.RebuildEmbeddings(cctx)
	}()
	<-entered2
	cancel()
	close(release2)
	if err := <-doneCh; !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled from cancelled RebuildEmbeddings, got %v", err)
	}

	blockFirst = false
	if err := svc.RebuildEmbeddings(ctx); err != nil {
		t.Fatalf("subsequent RebuildEmbeddings after cancelled run should succeed, got %v", err)
	}

	svc.Close()
	if _, err := svc.StartRebuild(); !errors.Is(err, ErrServiceClosed) {
		t.Fatalf("expected ErrServiceClosed after Close, got %v", err)
	}
}

func TestRebuildConcurrentMixedErrorTypesNeverPanics(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)

	var phase atomic.Int32 // 0 = seed, 1 = rebuild failing with mixed concrete error types
	var callSeq atomic.Int32
	var barrier sync.WaitGroup
	barrier.Add(2)

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn: func(text string) ([]float32, error) {
			if phase.Load() == 0 {
				return []float32{1, 0}, nil
			}
			n := callSeq.Add(1)
			if n == 1 {
				// Probe row succeeds with 2 dims so batch workers run concurrently.
				return []float32{0, 1}, nil
			}
			switch n {
			case 2:
				barrier.Done()
				barrier.Wait()
				return nil, &url.Error{Op: "Post", URL: "http://127.0.0.1", Err: errors.New("connection refused")}
			case 3:
				barrier.Done()
				barrier.Wait()
				return nil, errors.New("plain error string")
			default:
				// Dimension mismatch produces *fmt.wrapError / *errors.errorString.
				return []float32{1, 0, 0}, nil
			}
		},
	}

	svc := NewService(db, func() *config.Config { return config.Default(t.TempDir()) }, emb)
	defer svc.Close()

	for _, content := range []string{"mem-1", "mem-2", "mem-3", "mem-4"} {
		if _, err := svc.Create(ctx, store.CreateInput{Content: content}); err != nil {
			t.Fatal(err)
		}
	}

	phase.Store(1)
	err := svc.RebuildEmbeddings(ctx)
	if err == nil {
		t.Fatal("expected rebuild error when concurrent workers fail with mixed error types")
	}
	if !strings.Contains(err.Error(), "existing vectors preserved") {
		t.Fatalf("expected aborted rebuild message preserving vectors, got: %v", err)
	}
	prog := svc.RebuildProgress()
	if prog.Status != "error" || prog.Error == "" {
		t.Fatalf("expected rebuild status=error, got %+v", prog)
	}
	stats, err := db.GetStats(ctx)
	if err != nil || stats.WithVectors != 4 {
		t.Fatalf("expected existing 4 vectors preserved after failed rebuild, got stats=%+v err=%v", stats, err)
	}
}

func TestSearchAndRetrieveExcludeIDs(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.QueryRewriting = false

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn: func(text string) ([]float32, error) {
			switch {
			case strings.Contains(text, "alpha"):
				return []float32{1.0, 0.0}, nil
			case strings.Contains(text, "beta"):
				return []float32{0.9, 0.435}, nil
			default:
				return []float32{0.8, 0.6}, nil
			}
		},
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	m1, err := svc.Create(ctx, store.CreateInput{Content: "alpha Go CLI preference"})
	if err != nil {
		t.Fatal(err)
	}
	m2, err := svc.Create(ctx, store.CreateInput{Content: "beta Go CLI testing rule"})
	if err != nil {
		t.Fatal(err)
	}
	m3, err := svc.Create(ctx, store.CreateInput{Content: "gamma Go CLI build tip"})
	if err != nil {
		t.Fatal(err)
	}

	// Vector retrieve excluding m1 backfills m2 and m3 up to limit=2 and does not bump m1 accessCount.
	ret, err := svc.Retrieve(ctx, RetrieveRequest{
		Message:    "alpha Go CLI",
		Limit:      2,
		ExcludeIDs: []string{" ", m1.Memory.ID},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(ret.UsedMemories) != 2 {
		t.Fatalf("expected 2 backfilled memories, got %+v", ret.UsedMemories)
	}
	for _, u := range ret.UsedMemories {
		if u.ID == m1.Memory.ID {
			t.Fatalf("excluded memory %s returned in Retrieve", m1.Memory.ID)
		}
	}
	if strings.Contains(ret.Context, "alpha Go CLI preference") {
		t.Fatalf("excluded memory leaked into formatted context: %s", ret.Context)
	}
	gotM1, err := svc.Get(ctx, m1.Memory.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotM1.Metadata.AccessCount != 0 {
		t.Fatalf("excluded memory accessCount should stay 0, got %d", gotM1.Metadata.AccessCount)
	}

	// Excluding all matching IDs yields empty Context and UsedMemories.
	emptyRet, err := svc.Retrieve(ctx, RetrieveRequest{
		Message:    "alpha Go CLI",
		Limit:      5,
		ExcludeIDs: []string{m1.Memory.ID, m2.Memory.ID, m3.Memory.ID},
	})
	if err != nil {
		t.Fatal(err)
	}
	if emptyRet.Context != "" || len(emptyRet.UsedMemories) != 0 {
		t.Fatalf("expected empty result when all hits excluded, got %+v", emptyRet)
	}

	// Lexical fallback mode also honors ExcludeIDs and backfills fresh hits.
	lexSvc := NewService(db, func() *config.Config { return cfg }, nil)
	defer lexSvc.Close()
	lexRes, err := lexSvc.Search(ctx, SearchRequest{
		Query:      "Go CLI",
		Limit:      2,
		ExcludeIDs: []string{m1.Memory.ID},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !lexRes.ByWords || len(lexRes.Results) != 2 {
		t.Fatalf("expected 2 lexical results after excluding m1, got byWords=%v results=%+v", lexRes.ByWords, lexRes.Results)
	}
	for _, r := range lexRes.Results {
		if r.ID == m1.Memory.ID {
			t.Fatalf("excluded memory %s returned in lexical search", m1.Memory.ID)
		}
	}

	// Over-fetch compensation: excluding >40 vector hits still backfills fresh candidates cleanly.
	bulkDB := openTestDB(t)
	bulkSvc := NewService(bulkDB, func() *config.Config { return cfg }, &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "dim2"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0}, nil },
	})
	defer bulkSvc.Close()
	excluded42 := make([]string, 0, 42)
	for i := range 45 {
		cr, cerr := bulkSvc.Create(ctx, store.CreateInput{Content: fmt.Sprintf("bulk memory item %02d", i)})
		if cerr != nil {
			t.Fatal(cerr)
		}
		if i < 42 {
			excluded42 = append(excluded42, cr.Memory.ID)
		}
	}
	bulkRes, err := bulkSvc.Search(ctx, SearchRequest{
		Query:      "bulk memory",
		Limit:      3,
		ExcludeIDs: excluded42,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(bulkRes.Results) != 3 {
		t.Fatalf("expected 3 remaining candidates after excluding 42/45 hits, got %d", len(bulkRes.Results))
	}
}

func TestSearchAndRetrieveProjectAliases(t *testing.T) {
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

	legacy, err := svc.Create(ctx, store.CreateInput{
		Content:   "Legacy project rule: run make ci",
		ProjectID: "Tea-Memory",
	})
	if err != nil {
		t.Fatal(err)
	}
	canonical, err := svc.Create(ctx, store.CreateInput{
		Content:   "Canonical project rule: zero CGO",
		ProjectID: "github.com/futuretea/tea-memory",
	})
	if err != nil {
		t.Fatal(err)
	}
	other, err := svc.Create(ctx, store.CreateInput{
		Content:   "Other repo rule: use Python",
		ProjectID: "github.com/futuretea/other-repo",
	})
	if err != nil {
		t.Fatal(err)
	}

	res, err := svc.Search(ctx, SearchRequest{
		Query:          "project rule",
		Limit:          10,
		ProjectID:      "github.com/futuretea/tea-memory",
		ProjectAliases: []string{"tea-memory"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Results) != 3 {
		t.Fatalf("expected 3 results, got %d", len(res.Results))
	}
	// Canonical and legacy alias must outrank the penalized other project and both have ProjectSame=true.
	if res.Results[2].ID != other.Memory.ID || res.Results[2].ProjectSame == nil || *res.Results[2].ProjectSame {
		t.Fatalf("expected other repo ranked last with ProjectSame=false, got %+v", res.Results[2])
	}
	seenTop := map[string]bool{}
	for _, r := range res.Results[:2] {
		seenTop[r.ID] = true
		if r.ProjectSame == nil || !*r.ProjectSame {
			t.Fatalf("expected ProjectSame=true for %s (%s), got %+v", r.ID, r.ProjectID, r.ProjectSame)
		}
	}
	if !seenTop[legacy.Memory.ID] || !seenTop[canonical.Memory.ID] {
		t.Fatalf("expected both legacy and canonical in top 2, got %+v", seenTop)
	}

	// Formatted context must label legacy alias as (this project) with zero "from another project" warning when only current matches.
	ret, err := svc.Retrieve(ctx, RetrieveRequest{
		Message:        "project rule",
		Limit:          2,
		ProjectID:      "github.com/futuretea/tea-memory",
		ProjectAliases: []string{"tea-memory"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(ret.Context, "from another project") {
		t.Fatalf("legacy alias must not be labeled as another project:\n%s", ret.Context)
	}
	if !strings.Contains(ret.Context, "(this project)") {
		t.Fatalf("expected (this project) label in formatted context:\n%s", ret.Context)
	}

	// OnlyProject matching ProjectID includes aliases; distinct OnlyProject MUST NOT be widened by ProjectAliases.
	sameOnly, err := svc.Search(ctx, SearchRequest{
		Query:          "project rule",
		Limit:          10,
		ProjectID:      "github.com/futuretea/tea-memory",
		OnlyProject:    "github.com/futuretea/tea-memory",
		ProjectAliases: []string{"tea-memory"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(sameOnly.Results) != 2 {
		t.Fatalf("expected OnlyProject matching ProjectID to return canonical+alias (2), got %d", len(sameOnly.Results))
	}

	diffOnly, err := svc.Search(ctx, SearchRequest{
		Query:          "project rule",
		Limit:          10,
		ProjectID:      "github.com/futuretea/tea-memory",
		OnlyProject:    "github.com/futuretea/other-repo",
		ProjectAliases: []string{"tea-memory"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(diffOnly.Results) != 1 || diffOnly.Results[0].ID != other.Memory.ID {
		t.Fatalf("distinct OnlyProject must not be widened by ProjectAliases, got %+v", diffOnly.Results)
	}
}
