package daemon

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestListenRejectsNonLoopback(t *testing.T) {
	if _, err := Listen("0.0.0.0:23101"); err == nil {
		t.Fatal("expected non-loopback listen rejected")
	}
}

func TestAcquireLockIsExclusiveUnderConcurrency(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "daemon.lock")
	const contenders = 12
	var wins atomic.Int32
	var winner *Lock
	var mu sync.Mutex
	var wg sync.WaitGroup
	start := make(chan struct{})

	for range contenders {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			l, err := AcquireLock(lockPath)
			if err == nil {
				wins.Add(1)
				mu.Lock()
				winner = l
				mu.Unlock()
			}
		}()
	}
	close(start)
	wg.Wait()

	if wins.Load() != 1 {
		t.Fatalf("expected exactly 1 lock winner, got %d", wins.Load())
	}
	// A second acquire while held must fail.
	if _, err := AcquireLock(lockPath); err == nil {
		t.Fatal("expected second AcquireLock while held to fail")
	}
	winner.Release()

	// After release, re-acquire succeeds.
	re, err := AcquireLock(lockPath)
	if err != nil {
		t.Fatalf("expected re-acquire after release to succeed, got %v", err)
	}
	re.Release()
}

func TestAuthFailsClosedWhenServerTokenEmpty(t *testing.T) {
	srv := &Server{Token: ""}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/api/memories")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 when server token empty, got %d", resp.StatusCode)
	}
}

func TestHTTPAuthAndCRUDFlow(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	cfg.Memory.Providers["openai"] = config.ProviderConfig{
		Type:    "openai",
		APIKey:  "sk-proj-secretshouldneverleak123456789",
		Enabled: true,
	}

	db, err := store.Open(filepath.Join(dir, "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	local := localembed.NewRunner(cfg.ModelsDir())
	defer local.Close()
	emb := &embeddings.Client{Cfg: func() *config.Config { return cfg }, Local: local}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	token, err := GenerateToken()
	if err != nil {
		t.Fatal(err)
	}
	srv := &Server{
		Cfg:   func() *config.Config { return cfg },
		Svc:   svc,
		Local: local,
		Token: token,
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/api/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("health check failed: status=%v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	resp, err = http.Get(ts.URL + "/api/memories")
	if err != nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	cl := &Client{BaseURL: ts.URL, Token: token, HTTP: ts.Client()}
	ctx := context.Background()

	var created memory.CreateResult
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories", map[string]any{
		"content":   "User prefers clean Go CLI tools",
		"projectId": "tea-memory",
		"agentId":   "tea",
	}, &created); err != nil {
		t.Fatalf("POST /api/memories failed: %v", err)
	}
	if created.Memory == nil || created.Memory.ID == "" {
		t.Fatalf("unexpected create response: %+v", created)
	}

	var sr memory.SearchResult
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/search", map[string]any{
		"query":     "Go CLI tools",
		"projectId": "tea-memory",
	}, &sr); err != nil {
		t.Fatalf("POST /api/memories/search failed: %v", err)
	}
	if !sr.ByWords || !sr.NoEmbeddingModel || len(sr.Results) != 1 {
		t.Fatalf("unexpected search response: %+v", sr)
	}

	var rr memory.RetrieveResult
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/retrieve", map[string]any{
		"message":   "Go CLI tools",
		"projectId": "tea-memory",
	}, &rr); err != nil {
		t.Fatalf("POST /api/memories/retrieve failed: %v", err)
	}
	if len(rr.UsedMemories) != 1 || rr.Context == "" {
		t.Fatalf("unexpected retrieve response: %+v", rr)
	}

	var er memory.ExtractResult
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/extract", map[string]any{
		"messages": []map[string]any{
			{"role": "user", "content": "hi"},
			{"role": "assistant", "content": "hello"},
		},
	}, &er); err != nil {
		t.Fatalf("POST /api/memories/extract failed: %v", err)
	}
	if er.Skipped == "" {
		t.Fatalf("expected skipped extract result when no LLM configured, got %+v", er)
	}

	var cfgResp map[string]any
	if err := cl.DoJSON(ctx, http.MethodGet, "/api/config", nil, &cfgResp); err != nil {
		t.Fatalf("GET /api/config failed: %v", err)
	}
	mem := cfgResp["memory"].(map[string]any)
	provs := mem["providers"].(map[string]any)
	op := provs["openai"].(map[string]any)
	if _, leaked := op["apiKey"]; leaked {
		t.Fatal("GET /api/config leaked apiKey")
	}

	// Verify limit=0 normalizes to 100 in response metadata.
	var listResp map[string]any
	if err := cl.DoJSON(ctx, http.MethodGet, "/api/memories?limit=0", nil, &listResp); err != nil {
		t.Fatalf("GET /api/memories?limit=0 failed: %v", err)
	}
	if listResp["limit"] != float64(100) {
		t.Fatalf("expected normalized limit=100, got %v", listResp["limit"])
	}

	if err := cl.DoJSON(ctx, http.MethodDelete, "/api/memories/"+created.Memory.ID, nil, nil); err != nil {
		t.Fatalf("DELETE /api/memories/{id} failed: %v", err)
	}

	var sleepSt memory.SleepStatus
	if err := cl.DoJSON(ctx, http.MethodGet, "/api/memories/sleep/status", nil, &sleepSt); err != nil {
		t.Fatalf("GET /api/memories/sleep/status failed: %v", err)
	}
	if sleepSt.Sleeping || sleepSt.NextRunDate == "" {
		t.Fatalf("unexpected sleep status: %+v", sleepSt)
	}

	var previewResp struct {
		Success bool                      `json:"success"`
		Report  memory.SleepPreviewReport `json:"report"`
	}
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/sleep/preview", nil, &previewResp); err != nil {
		t.Fatalf("POST /api/memories/sleep/preview failed: %v", err)
	}
	if !previewResp.Success {
		t.Fatalf("unexpected sleep preview response: %+v", previewResp)
	}

	var runResp struct {
		Success bool           `json:"success"`
		RunID   string         `json:"runId"`
		Status  string         `json:"status"`
		Run     store.SleepRun `json:"run"`
	}
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/sleep/run", nil, &runResp); err != nil {
		t.Fatalf("POST /api/memories/sleep/run failed: %v", err)
	}
	if !runResp.Success || runResp.RunID == "" || runResp.Status != "running" || runResp.Run.ID != runResp.RunID {
		t.Fatalf("expected async 202 sleep run start response, got: %+v", runResp)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		var st memory.SleepStatus
		if err := cl.DoJSON(ctx, http.MethodGet, "/api/memories/sleep/status", nil, &st); err != nil {
			t.Fatal(err)
		}
		if !st.Sleeping && st.LastRun != nil && st.LastRun.ID == runResp.RunID && st.LastRun.Status == "completed" {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for async sleep run %s to complete", runResp.RunID)
}

type stubDaemonEmbedder struct {
	provider *embeddings.Provider
	fn       func(ctx context.Context, text string) ([]float32, error)
}

func (e *stubDaemonEmbedder) Resolve() (*embeddings.Provider, error) {
	if e.provider == nil {
		return nil, embeddings.ErrNoProvider
	}
	return e.provider, nil
}
func (e *stubDaemonEmbedder) Embed(ctx context.Context, text string) ([]float32, string, error) {
	p, err := e.Resolve()
	if err != nil {
		return nil, "", err
	}
	v, err := e.EmbedWith(ctx, p, text)
	if err != nil {
		return nil, "", err
	}
	return v, p.Type + ":" + p.Model, nil
}
func (e *stubDaemonEmbedder) EmbedWith(ctx context.Context, _ *embeddings.Provider, text string) ([]float32, error) {
	return e.fn(ctx, text)
}

type stubDaemonLLM struct {
	model string
	fn    func(ctx context.Context, req llm.Request) (*llm.Response, error)
}

func (l *stubDaemonLLM) ConfiguredModel() string { return l.model }
func (l *stubDaemonLLM) Complete(ctx context.Context, req llm.Request) (*llm.Response, error) {
	return l.fn(ctx, req)
}

func TestDaemonAsyncJobMutualExclusionReturns409AndRebuildPoll(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	db, err := store.Open(filepath.Join(dir, "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	entered := make(chan struct{}, 2)
	release := make(chan struct{})
	var block atomic.Bool
	emb := &stubDaemonEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		fn: func(ctx context.Context, _ string) ([]float32, error) {
			if block.Load() {
				select {
				case entered <- struct{}{}:
				default:
				}
				select {
				case <-release:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			return []float32{1, 0}, nil
		},
	}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	ctx := context.Background()
	if _, err := svc.Create(ctx, store.CreateInput{Content: "Slow rebuild test memory"}); err != nil {
		t.Fatal(err)
	}

	token, _ := GenerateToken()
	srv := &Server{Cfg: func() *config.Config { return cfg }, Svc: svc, Token: token}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	cl := &Client{BaseURL: ts.URL, Token: token, HTTP: ts.Client()}

	block.Store(true)
	reqCtx, cancelReq := context.WithTimeout(ctx, 5*time.Second)
	defer cancelReq()
	req, _ := http.NewRequestWithContext(reqCtx, http.MethodPost, ts.URL+"/api/memories/rebuild", nil)
	req.Header.Set("X-Tea-Memory-Token", token)
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("expected 202 Accepted from POST /api/memories/rebuild, got %d", resp.StatusCode)
	}
	<-entered

	// Concurrent rebuild, sleep run, and sleep preview must all return 409 Conflict.
	for _, path := range []string{"/api/memories/rebuild", "/api/memories/sleep/run", "/api/memories/sleep/preview"} {
		err := cl.DoJSON(ctx, http.MethodPost, path, nil, nil)
		var herr *HTTPStatusError
		if !errors.As(err, &herr) || herr.StatusCode != http.StatusConflict {
			t.Fatalf("expected 409 Conflict on %s during active rebuild, got %v", path, err)
		}
	}

	close(release)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		var prog memory.RebuildProgress
		if err := cl.DoJSONWithTimeout(ctx, 2*time.Second, http.MethodGet, "/api/memories/rebuild-progress", nil, &prog); err != nil {
			t.Fatal(err)
		}
		if prog.JobID != "" && prog.Status == "completed" {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatal("timed out waiting for async rebuild completion")
}

func TestDaemonShutdownDrainsActiveJobsAndWaitLockHasNoSideEffect(t *testing.T) {
	// WaitLockReleased on an empty non-existent path must return nil without creating files.
	emptyDir := filepath.Join(t.TempDir(), "never-created")
	if err := WaitLockReleased(context.Background(), filepath.Join(emptyDir, "daemon.lock"), time.Second); err != nil {
		t.Fatalf("WaitLockReleased on missing lock failed: %v", err)
	}
	if _, err := os.Stat(emptyDir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("WaitLockReleased created directory as side effect: err=%v", err)
	}

	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.Sleep.LLMEnabled = true
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.99
	db, err := store.Open(filepath.Join(dir, "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	emb := &stubDaemonEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		fn: func(_ context.Context, text string) ([]float32, error) {
			if text == "mem-a" {
				return []float32{0.95, 0.31}, nil
			}
			return []float32{0.70, 0.71}, nil
		},
	}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
	_, _ = svc.Create(context.Background(), store.CreateInput{Content: "mem-a"})
	_, _ = svc.Create(context.Background(), store.CreateInput{Content: "mem-b"})

	entered := make(chan struct{})
	svc.LLM = &stubDaemonLLM{
		model: "openai:gpt-4o-mini",
		fn: func(ctx context.Context, _ llm.Request) (*llm.Response, error) {
			close(entered)
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}

	ln, err := Listen("127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	lockPath := filepath.Join(dir, "daemon.lock")
	lock, err := AcquireLock(lockPath)
	if err != nil {
		t.Fatal(err)
	}
	token, _ := GenerateToken()
	serveCtx, cancelServe := context.WithCancel(context.Background())
	srv := &Server{
		Cfg:        func() *config.Config { return cfg },
		Svc:        svc,
		Token:      token,
		OnShutdown: cancelServe,
	}
	serveDone := make(chan error, 1)
	go func() {
		defer lock.Release()
		defer svc.Close()
		serveDone <- srv.Serve(serveCtx, ln)
	}()

	baseURL := "http://" + ln.Addr().String()
	// Unauthenticated POST /api/shutdown must fail closed with 401.
	resp, err := http.Post(baseURL+"/api/shutdown", "application/json", nil)
	if err != nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauthenticated /api/shutdown, got %v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	cl := &Client{BaseURL: baseURL, Token: token}
	var startResp struct {
		RunID string `json:"runId"`
	}
	if err := cl.DoJSONWithTimeout(context.Background(), 5*time.Second, http.MethodPost, "/api/memories/sleep/run", nil, &startResp); err != nil {
		t.Fatalf("start sleep run failed: %v", err)
	}
	<-entered

	// Trigger authenticated shutdown while sleep run is active; must return 202 and drain cleanly.
	shutReq, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/api/shutdown", nil)
	shutReq.Header.Set("X-Tea-Memory-Token", token)
	shutResp, err := (&http.Client{Timeout: 5 * time.Second}).Do(shutReq)
	if err != nil {
		t.Fatalf("POST /api/shutdown failed: %v", err)
	}
	_ = shutResp.Body.Close()
	if shutResp.StatusCode != http.StatusAccepted {
		t.Fatalf("expected 202 Accepted from POST /api/shutdown, got %d", shutResp.StatusCode)
	}
	if err := WaitLockReleased(context.Background(), lockPath, 5*time.Second); err != nil {
		t.Fatalf("WaitLockReleased failed after shutdown: %v", err)
	}
	if err := <-serveDone; err != nil {
		t.Fatalf("Server.Serve returned error on graceful shutdown: %v", err)
	}
	runRow, err := db.GetSleepRun(context.Background(), startResp.RunID)
	if err != nil || runRow.Status != "cancelled" {
		t.Fatalf("expected interrupted sleep run persisted as cancelled, got %+v err=%v", runRow, err)
	}
}

func TestDaemonSleepPreviewCancelsOnClientDisconnect(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.Sleep.LLMEnabled = true
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.99
	db, err := store.Open(filepath.Join(dir, "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	emb := &stubDaemonEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		fn: func(_ context.Context, text string) ([]float32, error) {
			if text == "preview-a" {
				return []float32{0.95, 0.31}, nil
			}
			return []float32{0.70, 0.71}, nil
		},
	}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()
	_, _ = svc.Create(context.Background(), store.CreateInput{Content: "preview-a"})
	_, _ = svc.Create(context.Background(), store.CreateInput{Content: "preview-b"})

	entered := make(chan struct{})
	aborted := make(chan struct{})
	svc.LLM = &stubDaemonLLM{
		model: "openai:gpt-4o-mini",
		fn: func(ctx context.Context, _ llm.Request) (*llm.Response, error) {
			close(entered)
			<-ctx.Done()
			close(aborted)
			return nil, ctx.Err()
		},
	}

	token, _ := GenerateToken()
	srv := &Server{Cfg: func() *config.Config { return cfg }, Svc: svc, Token: token}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	cl := &Client{BaseURL: ts.URL, Token: token, HTTP: ts.Client()}

	pctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		var out map[string]any
		errCh <- cl.DoJSONWithTimeout(pctx, 0, http.MethodPost, "/api/memories/sleep/preview", nil, &out)
	}()
	<-entered
	cancel()

	select {
	case <-aborted:
	case <-time.After(3 * time.Second):
		t.Fatal("sleep preview did not abort when client cancelled")
	}
	if err := <-errCh; err == nil {
		t.Fatal("expected cancelled error from client")
	}
}

func TestDaemonActiveSleepReturns202And409WithRunIDAndShutdownAbortsPreview(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.Sleep.LLMEnabled = true
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.99
	db, err := store.Open(filepath.Join(dir, "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	emb := &stubDaemonEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		fn: func(_ context.Context, text string) ([]float32, error) {
			if text == "sleep-a" {
				return []float32{0.95, 0.31}, nil
			}
			return []float32{0.70, 0.71}, nil
		},
	}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
	_, _ = svc.Create(context.Background(), store.CreateInput{Content: "sleep-a"})
	_, _ = svc.Create(context.Background(), store.CreateInput{Content: "sleep-b"})

	sleepEntered := make(chan struct{})
	sleepRelease := make(chan struct{})
	previewEntered := make(chan struct{})
	previewAborted := make(chan struct{})
	var phase atomic.Int32 // 0 = sleep run, 1 = sleep preview
	svc.LLM = &stubDaemonLLM{
		model: "openai:gpt-4o-mini",
		fn: func(ctx context.Context, _ llm.Request) (*llm.Response, error) {
			if phase.Load() == 0 {
				close(sleepEntered)
				select {
				case <-sleepRelease:
					return &llm.Response{Text: `{"delete": [], "synthesize": []}`}, nil
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			close(previewEntered)
			<-ctx.Done()
			close(previewAborted)
			return nil, ctx.Err()
		},
	}

	ln, err := Listen("127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	token, _ := GenerateToken()
	serveCtx, cancelServe := context.WithCancel(context.Background())
	srv := &Server{
		Cfg:        func() *config.Config { return cfg },
		Svc:        svc,
		Token:      token,
		OnShutdown: cancelServe,
	}
	serveDone := make(chan error, 1)
	go func() {
		defer svc.Close()
		serveDone <- srv.Serve(serveCtx, ln)
	}()

	baseURL := "http://" + ln.Addr().String()
	httpCl := &http.Client{Timeout: 5 * time.Second}

	// 1. POST /api/memories/sleep/run must return explicit 202 Accepted.
	startReq, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/api/memories/sleep/run", nil)
	startReq.Header.Set("X-Tea-Memory-Token", token)
	startResp, err := httpCl.Do(startReq)
	if err != nil {
		t.Fatal(err)
	}
	var started struct {
		RunID  string `json:"runId"`
		Status string `json:"status"`
	}
	_ = json.NewDecoder(startResp.Body).Decode(&started)
	_ = startResp.Body.Close()
	if startResp.StatusCode != http.StatusAccepted || started.RunID == "" || started.Status != "running" {
		t.Fatalf("expected 202 Accepted with running runId, got code=%d body=%+v", startResp.StatusCode, started)
	}
	<-sleepEntered

	// 2. Concurrent POST /api/memories/sleep/run returns 409 Conflict with currentRunId.
	dupReq, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/api/memories/sleep/run", nil)
	dupReq.Header.Set("X-Tea-Memory-Token", token)
	dupResp, err := httpCl.Do(dupReq)
	if err != nil {
		t.Fatal(err)
	}
	var dupBody map[string]any
	_ = json.NewDecoder(dupResp.Body).Decode(&dupBody)
	_ = dupResp.Body.Close()
	if dupResp.StatusCode != http.StatusConflict || dupBody["currentRunId"] != started.RunID {
		t.Fatalf("expected 409 Conflict with currentRunId=%s, got code=%d body=%+v", started.RunID, dupResp.StatusCode, dupBody)
	}

	// 3. Concurrent POST /api/memories/rebuild returns 409 Conflict.
	cl := &Client{BaseURL: baseURL, Token: token, HTTP: httpCl}
	err = cl.DoJSON(context.Background(), http.MethodPost, "/api/memories/rebuild", nil, nil)
	var herr *HTTPStatusError
	if !errors.As(err, &herr) || herr.StatusCode != http.StatusConflict {
		t.Fatalf("expected 409 Conflict from /api/memories/rebuild during active sleep, got %v", err)
	}

	// 4. Concurrent POST /api/memories/sleep/preview returns 200 with non-empty report.skipped.
	var skipPrev struct {
		Success bool                      `json:"success"`
		Report  memory.SleepPreviewReport `json:"report"`
	}
	if err := cl.DoJSON(context.Background(), http.MethodPost, "/api/memories/sleep/preview", nil, &skipPrev); err != nil {
		t.Fatalf("sleep preview during active sleep failed: %v", err)
	}
	if !skipPrev.Success || skipPrev.Report.Skipped == "" {
		t.Fatalf("expected skipped sleep preview during active sleep, got %+v", skipPrev)
	}

	// Finish sleep run so we can verify POST /api/shutdown cancels in-flight sync sleep preview via BaseContext.
	close(sleepRelease)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		var st memory.SleepStatus
		if err := cl.DoJSON(context.Background(), http.MethodGet, "/api/memories/sleep/status", nil, &st); err != nil {
			t.Fatal(err)
		}
		if !st.Sleeping {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}

	phase.Store(1)
	prevDone := make(chan error, 1)
	go func() {
		var out map[string]any
		prevDone <- cl.DoJSONWithTimeout(context.Background(), 0, http.MethodPost, "/api/memories/sleep/preview", nil, &out)
	}()
	<-previewEntered

	// Trigger POST /api/shutdown -> BaseContext cancels the in-flight synchronous sleep preview immediately.
	shutReq, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/api/shutdown", nil)
	shutReq.Header.Set("X-Tea-Memory-Token", token)
	shutResp, err := httpCl.Do(shutReq)
	if err != nil {
		t.Fatalf("POST /api/shutdown failed: %v", err)
	}
	_ = shutResp.Body.Close()
	if shutResp.StatusCode != http.StatusAccepted {
		t.Fatalf("expected 202 Accepted from POST /api/shutdown, got %d", shutResp.StatusCode)
	}

	select {
	case <-previewAborted:
	case <-time.After(3 * time.Second):
		t.Fatal("in-flight sleep preview did not abort on POST /api/shutdown")
	}
	<-prevDone
	if err := <-serveDone; err != nil {
		t.Fatalf("Server.Serve exited with error: %v", err)
	}
}

func TestHealthAndMetaIncludeVersion(t *testing.T) {
	srv := &Server{Token: "tok", Version: "0.2.0"}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/api/health")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from /api/health, got %d", resp.StatusCode)
	}
	var health map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&health); err != nil {
		t.Fatal(err)
	}
	if health["ok"] != true || health["version"] != "0.2.0" {
		t.Fatalf("unexpected /api/health payload: %+v", health)
	}

	metaPath := filepath.Join(t.TempDir(), "daemon.json")
	if err := WriteMeta(metaPath, Meta{
		PID:       1234,
		Addr:      "127.0.0.1:23101",
		Token:     "tok",
		Version:   "0.2.0",
		StartedAt: "2026-06-01T12:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	got, err := ReadMeta(metaPath)
	if err != nil {
		t.Fatal(err)
	}
	if got.Version != "0.2.0" {
		t.Fatalf("expected meta version 0.2.0, got %q", got.Version)
	}
}

func TestDaemonSearchRetrieveExcludeIDsAndProjectAliases(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	cfg.Memory.QueryRewriting = false
	db, err := store.Open(cfg.DBPath())
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	svc := memory.NewService(db, func() *config.Config { return cfg }, nil)
	defer svc.Close()

	m1, err := svc.Create(ctx, store.CreateInput{
		Content:   "tea-memory uses zero CGO sqlite",
		ProjectID: "tea-memory",
	})
	if err != nil {
		t.Fatal(err)
	}
	m2, err := svc.Create(ctx, store.CreateInput{
		Content:   "tea-memory runs loopback daemon with flock",
		ProjectID: "github.com/futuretea/tea-memory",
	})
	if err != nil {
		t.Fatal(err)
	}

	token := "test-token-exclude-aliases"
	srv := &Server{Cfg: func() *config.Config { return cfg }, Svc: svc, Token: token}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	cl := &Client{BaseURL: ts.URL, Token: token, HTTP: ts.Client()}

	var ret memory.RetrieveResult
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/retrieve", map[string]any{
		"message":        "tea-memory sqlite daemon",
		"projectId":      "github.com/futuretea/tea-memory",
		"projectAliases": []string{"tea-memory"},
		"excludeIds":     []string{m1.Memory.ID},
		"limit":          5,
	}, &ret); err != nil {
		t.Fatalf("POST /api/memories/retrieve failed: %v", err)
	}
	if len(ret.UsedMemories) != 1 || ret.UsedMemories[0].ID != m2.Memory.ID {
		t.Fatalf("expected only m2 after excluding m1, got %+v", ret.UsedMemories)
	}
	if strings.Contains(ret.Context, "from another project") {
		t.Fatalf("unexpected other-project label: %s", ret.Context)
	}

	var sr memory.SearchResult
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/search", map[string]any{
		"query":          "tea-memory",
		"projectId":      "github.com/futuretea/tea-memory",
		"projectAliases": []string{"tea-memory"},
		"limit":          5,
	}, &sr); err != nil {
		t.Fatalf("POST /api/memories/search failed: %v", err)
	}
	if len(sr.Results) != 2 {
		t.Fatalf("expected 2 results across canonical+alias, got %+v", sr.Results)
	}
	for _, r := range sr.Results {
		if r.ProjectSame == nil || !*r.ProjectSame {
			t.Fatalf("expected ProjectSame=true for %s (%s), got %+v", r.ID, r.ProjectID, r.ProjectSame)
		}
	}
}
