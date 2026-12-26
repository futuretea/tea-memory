package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestDoctorCorruptStorageReportsFailStatus(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}
	// Write non-SQLite garbage bytes so opening or querying memory.db must fail.
	if err := os.WriteFile(cfg.DBPath(), []byte("not-a-valid-sqlite-database-file"), 0o600); err != nil {
		t.Fatal(err)
	}

	var jsonOut, jsonErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "doctor", "--json"}, &jsonOut, &jsonErr); code != 0 {
		t.Fatalf("doctor --json exited %d: %s %s", code, jsonOut.String(), jsonErr.String())
	}
	var doc struct {
		Checks []doctorCheck `json:"checks"`
	}
	if err := json.Unmarshal(jsonOut.Bytes(), &doc); err != nil {
		t.Fatalf("invalid doctor JSON: %v\n%s", err, jsonOut.String())
	}
	var storageChk *doctorCheck
	for i := range doc.Checks {
		if doc.Checks[i].Name == "storage" {
			storageChk = &doc.Checks[i]
			break
		}
	}
	if storageChk == nil || storageChk.Status != "fail" {
		t.Fatalf("expected corrupt memory.db to produce storage check status=fail, got %+v", doc.Checks)
	}

	var textOut, textErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "doctor"}, &textOut, &textErr); code != 0 {
		t.Fatalf("doctor text exited %d: %s %s", code, textOut.String(), textErr.String())
	}
	if !strings.Contains(textOut.String(), "[fail] storage:") {
		t.Fatalf("expected [fail] storage line in doctor output, got:\n%s", textOut.String())
	}
}

func TestDaemonRestartWaitsForLockReleaseBeforeRespawn(t *testing.T) {
	dir := t.TempDir()
	lockPath := filepath.Join(dir, "daemon.lock")
	lock, err := daemon.AcquireLock(lockPath)
	if err != nil {
		t.Fatal(err)
	}
	// Simulate stopping window: daemon.json absent, daemon.lock released after 120ms.
	var released atomic.Bool
	go func() {
		time.Sleep(120 * time.Millisecond)
		lock.Release()
		released.Store(true)
	}()

	origEnsure := ensureClientFn
	t.Cleanup(func() { ensureClientFn = origEnsure })

	var ensureCalls atomic.Int32
	var lockHeldAtRespawn atomic.Bool
	ensureClientFn = func(_ context.Context, cfg *config.Config) (*daemon.Client, error) {
		ensureCalls.Add(1)
		held, _ := daemon.IsLockHeld(cfg.DaemonLockPath())
		lockHeldAtRespawn.Store(held)
		_ = daemon.WriteMeta(cfg.DaemonMetaPath(), daemon.Meta{
			PID:     4321,
			Addr:    "127.0.0.1:23101",
			Version: "0.2.0",
		})
		return &daemon.Client{BaseURL: "http://127.0.0.1:23101", Token: "tok"}, nil
	}

	var out, errBuf bytes.Buffer
	if code := run([]string{"--data-dir", dir, "daemon", "restart", "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("daemon restart failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	if ensureCalls.Load() != 1 {
		t.Fatalf("expected ensureClientFn called once, got %d", ensureCalls.Load())
	}
	if !released.Load() || lockHeldAtRespawn.Load() {
		t.Fatalf("ensureClientFn ran before daemon.lock was released: released=%v lockHeld=%v", released.Load(), lockHeldAtRespawn.Load())
	}
	var resp map[string]any
	if err := json.Unmarshal(out.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp["restarted"] != true || resp["wasRunning"] != true || resp["running"] != true || resp["pid"] != float64(4321) || resp["version"] != "0.2.0" {
		t.Fatalf("unexpected daemon restart response: %+v", resp)
	}
}

func TestDaemonStopReturnsErrorOnCancelledContext(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/memories/status" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ready":true}`))
			return
		}
		if r.URL.Path == "/api/shutdown" {
			<-r.Context().Done()
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	addr := strings.TrimPrefix(srv.URL, "http://")
	if err := daemon.WriteMeta(cfg.DaemonMetaPath(), daemon.Meta{
		PID:   os.Getpid(),
		Addr:  addr,
		Token: "tok",
	}); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	stopped, err := stopDaemonIfRunning(ctx, cfg)
	if !errors.Is(err, context.DeadlineExceeded) || stopped {
		t.Fatalf("expected (false, context.DeadlineExceeded) on cancelled shutdown, got stopped=%v err=%v", stopped, err)
	}
}

func TestDaemonBackendRunSleepFallsBackToRunsListWhenLastRunSuperseded(t *testing.T) {
	var statusCalls atomic.Int32
	var runsCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/memories/sleep/run":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"success":true,"runId":"run-42","status":"running","run":{"id":"run-42","status":"running"}}`))
		case "/api/memories/sleep/status":
			if statusCalls.Add(1) == 1 {
				_, _ = w.Write([]byte(`{"sleeping":true,"currentRunId":"run-42"}`))
				return
			}
			// lastRun is already a newer run-99, forcing fallback to /api/memories/sleep/runs.
			_, _ = w.Write([]byte(`{"sleeping":false,"currentRunId":"","lastRun":{"id":"run-99","status":"completed"}}`))
		case "/api/memories/sleep/runs":
			runsCalls.Add(1)
			_, _ = w.Write([]byte(`{"runs":[{"id":"run-99","status":"completed"},{"id":"run-42","status":"completed","archivedExact":2}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	b := &daemonBackend{
		cl:           &daemon.Client{BaseURL: srv.URL, Token: "tok", HTTP: srv.Client()},
		pollInterval: 10 * time.Millisecond,
	}
	run, err := b.RunSleep(context.Background(), nil)
	if err != nil {
		t.Fatalf("RunSleep with /sleep/runs fallback failed: %v", err)
	}
	if run == nil || run.ID != "run-42" || run.Status != "completed" || run.ArchivedExact != 2 || runsCalls.Load() != 1 {
		t.Fatalf("unexpected RunSleep fallback result: run=%+v runsCalls=%d", run, runsCalls.Load())
	}
}

func TestCLIDaemonModeFullCRUDAndSleepRuns(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}
	db, err := store.Open(cfg.DBPath())
	if err != nil {
		t.Fatal(err)
	}
	local := localembed.NewRunner(cfg.ModelsDir())
	emb := &embeddings.Client{Cfg: func() *config.Config { return cfg }, Local: local}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)

	lock, err := daemon.AcquireLock(cfg.DaemonLockPath())
	if err != nil {
		t.Fatal(err)
	}
	ln, err := daemon.Listen("127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	token, _ := daemon.GenerateToken()
	meta := daemon.Meta{PID: os.Getpid(), Addr: ln.Addr().String(), Token: token, StartedAt: time.Now().UTC().Format(time.RFC3339)}
	if err := daemon.WriteMeta(cfg.DaemonMetaPath(), meta); err != nil {
		t.Fatal(err)
	}
	serveCtx, cancelServe := context.WithCancel(context.Background())
	srv := &daemon.Server{
		Cfg:        func() *config.Config { return cfg },
		Svc:        svc,
		Local:      local,
		Token:      token,
		OnShutdown: cancelServe,
	}
	serveDone := make(chan error, 1)
	go func() {
		defer lock.Release()
		defer func() { svc.Close(); local.Close(); _ = db.Close() }()
		defer ln.Close()
		defer func() { _ = os.Remove(cfg.DaemonMetaPath()) }()
		serveDone <- srv.Serve(serveCtx, ln)
	}()

	execDaemonCLI := func(args ...string) (int, string, string) {
		var out, errBuf bytes.Buffer
		full := append([]string{"--data-dir", dir, "--json"}, args...)
		code := run(full, &out, &errBuf)
		return code, out.String(), errBuf.String()
	}

	code, out, errOut := execDaemonCLI("add", "--project", "demo", "Original daemon memory")
	if code != 0 {
		t.Fatalf("daemon add failed (%d): %s %s", code, out, errOut)
	}
	var added struct {
		Memory struct {
			ID string `json:"id"`
		} `json:"memory"`
	}
	if err := json.Unmarshal([]byte(out), &added); err != nil || added.Memory.ID == "" {
		t.Fatalf("unexpected daemon add JSON: %s", out)
	}

	if code, out, errOut = execDaemonCLI("search", "--project", "demo", "Original daemon"); code != 0 || !strings.Contains(out, added.Memory.ID) {
		t.Fatalf("daemon search failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut = execDaemonCLI("update", added.Memory.ID, "Updated daemon memory"); code != 0 || !strings.Contains(out, "Updated daemon memory") {
		t.Fatalf("daemon update failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut = execDaemonCLI("sleep", "run"); code != 0 || !strings.Contains(out, `"status": "completed"`) {
		t.Fatalf("daemon sleep run failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut = execDaemonCLI("sleep", "runs"); code != 0 || !strings.Contains(out, `"status": "completed"`) {
		t.Fatalf("daemon sleep runs failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut = execDaemonCLI("delete", added.Memory.ID); code != 0 {
		t.Fatalf("daemon delete failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut = execDaemonCLI("daemon", "stop"); code != 0 || !strings.Contains(out, `"stopped": true`) {
		t.Fatalf("daemon stop failed (%d): %s %s", code, out, errOut)
	}
	if err := <-serveDone; err != nil {
		t.Fatalf("daemon serve exited with error: %v", err)
	}
}

func TestDoctorAndStatusSurfaceExtractHealthFailure(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	cfg.Memory.LLMModel = "openai:gpt-4o-mini"
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OPENAI_API_KEY", "test-openai-key-not-secret")
	db, err := store.Open(cfg.DBPath())
	if err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/memories/status":
			_, _ = w.Write([]byte(`{"ready":true,"extractHealth":{"model":"openai:gpt-4o-mini","lastError":"upstream 401 unauthorized","lastFailedAt":"2026-06-01T12:00:00Z","consecutiveErrors":3}}`))
		case "/api/memories/stats":
			_, _ = w.Write([]byte(`{"total":2,"withVectors":0,"withoutVectors":2,"archiveTotal":0}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	addr := strings.TrimPrefix(srv.URL, "http://")
	if err := daemon.WriteMeta(cfg.DaemonMetaPath(), daemon.Meta{
		PID:   os.Getpid(),
		Addr:  addr,
		Token: "tok",
	}); err != nil {
		t.Fatal(err)
	}

	var docJSON, docErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "doctor", "--json"}, &docJSON, &docErr); code != 0 {
		t.Fatalf("doctor --json failed (%d): %s %s", code, docJSON.String(), docErr.String())
	}
	var doc struct {
		ExtractHealth *memory.ExtractHealth `json:"extractHealth"`
		Checks        []doctorCheck         `json:"checks"`
	}
	if err := json.Unmarshal(docJSON.Bytes(), &doc); err != nil {
		t.Fatalf("invalid doctor JSON: %v\n%s", err, docJSON.String())
	}
	if doc.ExtractHealth == nil || doc.ExtractHealth.ConsecutiveErrors != 3 {
		t.Fatalf("expected extractHealth in doctor JSON, got %+v", doc.ExtractHealth)
	}
	var llmChk, storageChk *doctorCheck
	for i := range doc.Checks {
		switch doc.Checks[i].Name {
		case "llm":
			llmChk = &doc.Checks[i]
		case "storage":
			storageChk = &doc.Checks[i]
		}
	}
	if storageChk == nil || storageChk.Status != "ok" {
		t.Fatalf("expected storage check ok, got %+v", doc.Checks)
	}
	if llmChk == nil || llmChk.Status != "warn" || !strings.Contains(llmChk.Summary, "3 extraction(s) failed") || !strings.Contains(llmChk.Summary, "upstream 401 unauthorized") {
		t.Fatalf("expected llm check downgraded to warn with failure summary, got %+v", llmChk)
	}

	var docText, docTextErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "doctor"}, &docText, &docTextErr); code != 0 {
		t.Fatalf("doctor text failed (%d): %s %s", code, docText.String(), docTextErr.String())
	}
	if !strings.Contains(docText.String(), "[warn] llm:") || !strings.Contains(docText.String(), "upstream 401 unauthorized") {
		t.Fatalf("expected [warn] llm with error in doctor output:\n%s", docText.String())
	}

	var statusText, statusErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "status"}, &statusText, &statusErr); code != 0 {
		t.Fatalf("status failed (%d): %s %s", code, statusText.String(), statusErr.String())
	}
	if !strings.Contains(statusText.String(), "Extract warning: 3 consecutive failure(s) on openai:gpt-4o-mini (upstream 401 unauthorized)") {
		t.Fatalf("expected Extract warning in status output:\n%s", statusText.String())
	}
}

func TestDaemonStatusSurfacesVersion(t *testing.T) {
	dir := t.TempDir()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/memories/status" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ready":true}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	addr := strings.TrimPrefix(srv.URL, "http://")
	if err := daemon.WriteMeta(filepath.Join(dir, "daemon.json"), daemon.Meta{
		PID:       os.Getpid(),
		Addr:      addr,
		Token:     "tok",
		Version:   "0.2.0",
		StartedAt: "2026-06-01T12:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}

	var jsonOut, errBuf bytes.Buffer
	if code := run([]string{"--data-dir", dir, "daemon", "status", "--json"}, &jsonOut, &errBuf); code != 0 {
		t.Fatalf("daemon status --json failed (%d): %s %s", code, jsonOut.String(), errBuf.String())
	}
	var st map[string]any
	if err := json.Unmarshal(jsonOut.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st["running"] != true || st["version"] != "0.2.0" {
		t.Fatalf("expected running daemon status with version 0.2.0, got %+v", st)
	}

	var textOut, textErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "daemon", "status"}, &textOut, &textErr); code != 0 {
		t.Fatalf("daemon status failed (%d): %s %s", code, textOut.String(), textErr.String())
	}
	if !strings.Contains(textOut.String(), "version=0.2.0") {
		t.Fatalf("expected version=0.2.0 in daemon status output:\n%s", textOut.String())
	}
}
