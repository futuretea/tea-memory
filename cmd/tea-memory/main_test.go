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

func TestCLIDirectAddSearchListUpdateDeleteAndDoctor(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}

	execCLI := func(args ...string) (int, string, string) {
		var out, errBuf bytes.Buffer
		full := append([]string{"--data-dir", dir, "--direct", "--json"}, args...)
		code := run(full, &out, &errBuf)
		return code, out.String(), errBuf.String()
	}

	code, out, errOut := execCLI("add", "--project", "demo", "User prefers Go and minimal CLIs")
	if code != 0 {
		t.Fatalf("add failed (%d): %s %s", code, out, errOut)
	}
	var added struct {
		Memory struct {
			ID string `json:"id"`
		} `json:"memory"`
	}
	if err := json.Unmarshal([]byte(out), &added); err != nil || added.Memory.ID == "" {
		t.Fatalf("unexpected add JSON: %s", out)
	}

	// Verify trailing --json after subcommand positional args works as documented in README.md.
	var trailingOut, trailingErr bytes.Buffer
	code = run([]string{"search", "--project", "demo", "minimal CLIs", "--json", "--direct", "--data-dir", dir}, &trailingOut, &trailingErr)
	if code != 0 {
		t.Fatalf("trailing --json search failed (%d): %s %s", code, trailingOut.String(), trailingErr.String())
	}
	var sr struct {
		OriginalQuery string `json:"originalQuery"`
		ByWords       bool   `json:"byWords"`
		Results       []struct {
			ID string `json:"id"`
		} `json:"results"`
	}
	if err := json.Unmarshal(trailingOut.Bytes(), &sr); err != nil || !sr.ByWords || sr.OriginalQuery != "minimal CLIs" || len(sr.Results) != 1 || sr.Results[0].ID != added.Memory.ID {
		t.Fatalf("unexpected trailing --json search output: %s", trailingOut.String())
	}

	code, out, errOut = execCLI("update", added.Memory.ID, "User prefers Go and Rust CLIs")
	if code != 0 {
		t.Fatalf("update failed (%d): %s %s", code, out, errOut)
	}

	code, out, errOut = execCLI("retrieve", "--project", "demo", "Go Rust CLIs")
	if code != 0 {
		t.Fatalf("retrieve failed (%d): %s %s", code, out, errOut)
	}
	var rr struct {
		Context      string `json:"context"`
		UsedMemories []struct {
			ID string `json:"id"`
		} `json:"usedMemories"`
	}
	if err := json.Unmarshal([]byte(out), &rr); err != nil || len(rr.UsedMemories) != 1 || rr.Context == "" {
		t.Fatalf("unexpected retrieve JSON: %s", out)
	}

	// Extract without configured LLM degrades cleanly with Skipped reason.
	code, out, errOut = execCLI("extract", "--user-msg", "hi", "--assistant-msg", "hello")
	if code != 0 {
		t.Fatalf("extract without LLM failed (%d): %s %s", code, out, errOut)
	}
	var er struct {
		Skipped string `json:"skipped"`
	}
	if err := json.Unmarshal([]byte(out), &er); err != nil || er.Skipped == "" {
		t.Fatalf("expected skipped extract result without LLM, got: %s", out)
	}

	// Destructive clear requires --yes.
	if code, _, _ := execCLI("clear"); code == 0 {
		t.Fatal("expected clear without --yes to fail")
	}

	code, _, errOut = execCLI("delete", added.Memory.ID)
	if code != 0 {
		t.Fatalf("delete failed (%d): %s", code, errOut)
	}

	code, out, errOut = execCLI("doctor")
	if code != 0 {
		t.Fatalf("doctor failed (%d): %s %s", code, out, errOut)
	}
	var doc map[string]any
	if err := json.Unmarshal([]byte(out), &doc); err != nil || doc["reuseTeaAuth"] != false {
		t.Fatalf("unexpected doctor JSON: %s", out)
	}

	for _, sub := range []string{"status", "preview", "run", "runs"} {
		code, out, errOut = execCLI("sleep", sub)
		if code != 0 {
			t.Fatalf("sleep %s failed (%d): %s %s", sub, code, out, errOut)
		}
	}
}

func TestConfigSetDoesNotPersistTransientEnvOverride(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("TEA_MEMORY_REUSE_TEA_AUTH", "1")

	var out, errBuf bytes.Buffer
	code := run([]string{"--data-dir", dir, "config", "set", "memory.enabled", "true"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("config set failed: %s %s", out.String(), errBuf.String())
	}

	persisted, err := config.LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if persisted.ReuseTeaAuth {
		t.Fatal("config set persisted transient TEA_MEMORY_REUSE_TEA_AUTH env override")
	}
}

func TestExtractGlobalFlagsBoolValues(t *testing.T) {
	gf := &appFlags{}
	rem, err := extractGlobalFlags([]string{"search", "--json=true", "--direct=true", "query", "--json=false", "--direct=false"}, gf)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if gf.asJSON || gf.direct {
		t.Fatalf("expected asJSON=false direct=false, got asJSON=%v direct=%v", gf.asJSON, gf.direct)
	}
	if len(rem) != 2 || rem[0] != "search" || rem[1] != "query" {
		t.Fatalf("unexpected remaining args: %v", rem)
	}

	gf2 := &appFlags{}
	if _, err := extractGlobalFlags([]string{"--json=true", "--direct=true", "stats"}, gf2); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !gf2.asJSON || !gf2.direct {
		t.Fatalf("expected asJSON=true direct=true, got asJSON=%v direct=%v", gf2.asJSON, gf2.direct)
	}

	if _, err := extractGlobalFlags([]string{"--json=notabool", "stats"}, &appFlags{}); err == nil {
		t.Fatal("expected invalid --json boolean value to return error")
	}
	if _, err := extractGlobalFlags([]string{"--direct=notabool", "stats"}, &appFlags{}); err == nil {
		t.Fatal("expected invalid --direct boolean value to return error")
	}
}

func TestDaemonMCPBackendReconnectsAfterTokenRotation(t *testing.T) {
	activeToken := "token-v1"
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Tea-Memory-Token") != activeToken {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":"unauthorized"}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ready":true,"rebuilding":false}`))
	}))
	defer ts.Close()

	// Rotate daemon token to v2 while backend still holds v1 client.
	activeToken = "token-v2"
	refreshes := 0
	b := &daemonBackend{
		cl: &daemon.Client{BaseURL: ts.URL, Token: "token-v1", HTTP: ts.Client()},
		ensureFn: func(context.Context) (*daemon.Client, error) {
			refreshes++
			return &daemon.Client{BaseURL: ts.URL, Token: "token-v2", HTTP: ts.Client()}, nil
		},
	}

	st, err := b.Status(context.Background())
	if err != nil {
		t.Fatalf("expected reconnect after 401 token rotation, got %v", err)
	}
	if !st.Ready || refreshes != 1 {
		t.Fatalf("unexpected status=%+v refreshes=%d", st, refreshes)
	}
}

func TestDaemonBackendTimeoutDoesNotRetryNonIdempotentPostAndPollNeverRespawns(t *testing.T) {
	// 1. Timeout on POST /api/memories MUST NOT trigger refresh or duplicate POST.
	var postCount atomic.Int32
	slowSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		postCount.Add(1)
		time.Sleep(150 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"memory":{"id":"m1","content":"ok"}}`))
	}))
	defer slowSrv.Close()

	var refreshes atomic.Int32
	b := &daemonBackend{
		cl: &daemon.Client{BaseURL: slowSrv.URL, Token: "tok", HTTP: slowSrv.Client()},
		ensureFn: func(context.Context) (*daemon.Client, error) {
			refreshes.Add(1)
			return &daemon.Client{BaseURL: slowSrv.URL, Token: "tok", HTTP: slowSrv.Client()}, nil
		},
	}
	_, err := b.doJSON(context.Background(), 40*time.Millisecond, http.MethodPost, "/api/memories", map[string]any{"content": "hello"}, nil)
	if err == nil {
		t.Fatal("expected timeout error")
	}
	if postCount.Load() != 1 || refreshes.Load() != 0 {
		t.Fatalf("timed-out POST must never retry or refresh: posts=%d refreshes=%d", postCount.Load(), refreshes.Load())
	}

	// 2. Active-job polling must NOT respawn daemon when server drops mid-poll.
	var pollSrv *httptest.Server
	pollSrv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodPost && r.URL.Path == "/api/memories/rebuild" {
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"success":true,"jobId":"job-1","status":"rebuilding","rebuild":{"jobId":"job-1","status":"rebuilding"}}`))
			return
		}
		if r.URL.Path == "/api/memories/rebuild-progress" {
			// Simulate daemon rotated/stopped -> 401 unauthorized mid-poll.
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":"unauthorized"}`))
		}
	}))
	defer pollSrv.Close()

	var pollRefreshes atomic.Int32
	pb := &daemonBackend{
		cl:           &daemon.Client{BaseURL: pollSrv.URL, Token: "tok", HTTP: pollSrv.Client()},
		pollInterval: 10 * time.Millisecond,
		ensureFn: func(context.Context) (*daemon.Client, error) {
			pollRefreshes.Add(1)
			return nil, errors.New("must not be called")
		},
	}
	if err := pb.RunRebuild(context.Background(), nil); err == nil || !strings.Contains(err.Error(), "daemon stopped or restarted") {
		t.Fatalf("expected daemon stopped/restarted error on mid-poll 401, got %v", err)
	}
	if pollRefreshes.Load() != 0 {
		t.Fatalf("rebuild poll must never call ensureFn/respawn, got %d", pollRefreshes.Load())
	}

	// 3. Orphan/stuck running sleep row (sleeping=false, currentRunId="", DB row still "running") exits cleanly without hanging.
	stuckSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/memories/sleep/run":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"success":true,"runId":"run-stuck","status":"running","run":{"id":"run-stuck","status":"running"}}`))
		case "/api/memories/sleep/status":
			_, _ = w.Write([]byte(`{"sleeping":false,"currentRunId":"","lastRun":{"id":"run-stuck","status":"running"}}`))
		}
	}))
	defer stuckSrv.Close()

	sb := &daemonBackend{
		cl:           &daemon.Client{BaseURL: stuckSrv.URL, Token: "tok", HTTP: stuckSrv.Client()},
		pollInterval: 10 * time.Millisecond,
	}
	if _, err := sb.RunSleep(context.Background(), nil); err == nil || !strings.Contains(err.Error(), "no longer active") {
		t.Fatalf("expected stuck running sleep exit error, got %v", err)
	}

	// 4. Context cancellation (SIGINT) detaches poll cleanly without killing daemon job.
	var cancelCalled atomic.Int32
	detachSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/memories/sleep/run":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"success":true,"runId":"run-bg","status":"running","run":{"id":"run-bg","status":"running"}}`))
		case "/api/memories/sleep/status":
			_, _ = w.Write([]byte(`{"sleeping":true,"currentRunId":"run-bg"}`))
		case "/api/memories/sleep/cancel":
			cancelCalled.Add(1)
			_, _ = w.Write([]byte(`{"success":true}`))
		}
	}))
	defer detachSrv.Close()

	db := &daemonBackend{
		cl:           &daemon.Client{BaseURL: detachSrv.URL, Token: "tok", HTTP: detachSrv.Client()},
		pollInterval: 20 * time.Millisecond,
	}
	dctx, dcancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer dcancel()
	if _, err := db.RunSleep(dctx, nil); err == nil || !strings.Contains(err.Error(), "disconnected while sleep run run-bg is still running") {
		t.Fatalf("expected clean detach message on ctx cancel, got %v", err)
	}
	if cancelCalled.Load() != 0 {
		t.Fatalf("CLI detach must not invoke /api/memories/sleep/cancel, got %d calls", cancelCalled.Load())
	}
}

func TestShouldReconnectDaemonExcludesTimeoutsAnd409(t *testing.T) {
	ctx := context.Background()
	if shouldReconnectDaemon(ctx, context.DeadlineExceeded) {
		t.Fatal("shouldReconnectDaemon must NOT retry on context.DeadlineExceeded")
	}
	if shouldReconnectDaemon(ctx, &daemon.HTTPStatusError{StatusCode: http.StatusConflict, Message: "busy"}) {
		t.Fatal("shouldReconnectDaemon must NOT retry on HTTP 409 Conflict")
	}
	if !shouldReconnectDaemon(ctx, &daemon.HTTPStatusError{StatusCode: http.StatusUnauthorized, Message: "unauthorized"}) {
		t.Fatal("shouldReconnectDaemon must still retry once on HTTP 401")
	}
}

func TestReadOnlyControlCommandsNeverSpawnDaemonAndStopWaitsThroughStoppingWindow(t *testing.T) {
	// Empty data directory: daemon status, daemon stop, and sleep cancel must NOT create lock files or spawn a daemon.
	emptyDir := filepath.Join(t.TempDir(), "fresh-home")
	for _, args := range [][]string{
		{"--data-dir", emptyDir, "daemon", "status", "--json"},
		{"--data-dir", emptyDir, "daemon", "stop", "--json"},
		{"--data-dir", emptyDir, "sleep", "cancel", "--json"},
	} {
		var out, errBuf bytes.Buffer
		if code := run(args, &out, &errBuf); code != 0 {
			t.Fatalf("command %v failed (%d): stdout=%s stderr=%s", args, code, out.String(), errBuf.String())
		}
	}
	if _, err := os.Stat(filepath.Join(emptyDir, "daemon.lock")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("control commands must not create daemon.lock as side effect: err=%v", err)
	}

	// Stopping window: daemon.json already removed, but daemon.lock is still held briefly by draining daemon.
	dir := t.TempDir()
	lockPath := filepath.Join(dir, "daemon.lock")
	lock, err := daemon.AcquireLock(lockPath)
	if err != nil {
		t.Fatal(err)
	}
	released := make(chan struct{})
	go func() {
		time.Sleep(150 * time.Millisecond)
		lock.Release()
		close(released)
	}()

	start := time.Now()
	var out, errBuf bytes.Buffer
	code := run([]string{"--data-dir", dir, "daemon", "stop", "--json"}, &out, &errBuf)
	elapsed := time.Since(start)
	if code != 0 {
		t.Fatalf("daemon stop during stopping window failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	select {
	case <-released:
	default:
		t.Fatalf("daemon stop returned early before daemon.lock released (elapsed=%v)", elapsed)
	}
}

func TestCLIDaemonModeEndToEndAsyncJobsAndGracefulStop(t *testing.T) {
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

	if code, out, errOut := execDaemonCLI("add", "--project", "demo", "Daemon mode CLI memory"); code != 0 {
		t.Fatalf("daemon add failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut := execDaemonCLI("list"); code != 0 || !strings.Contains(out, "Daemon mode CLI memory") {
		t.Fatalf("daemon list failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut := execDaemonCLI("stats"); code != 0 || !strings.Contains(out, `"total": 1`) {
		t.Fatalf("daemon stats failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut := execDaemonCLI("status"); code != 0 || !strings.Contains(out, `"ready": true`) {
		t.Fatalf("daemon status failed (%d): %s %s", code, out, errOut)
	}
	// Async sleep run through daemon must poll to completion and output completed SleepRun JSON.
	if code, out, errOut := execDaemonCLI("sleep", "run"); code != 0 || !strings.Contains(out, `"status": "completed"`) {
		t.Fatalf("daemon sleep run failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut := execDaemonCLI("daemon", "status"); code != 0 || !strings.Contains(out, `"running": true`) {
		t.Fatalf("daemon status cmd failed (%d): %s %s", code, out, errOut)
	}
	if code, out, errOut := execDaemonCLI("daemon", "stop"); code != 0 || !strings.Contains(out, `"stopped": true`) {
		t.Fatalf("daemon stop cmd failed (%d): %s %s", code, out, errOut)
	}
	if err := <-serveDone; err != nil {
		t.Fatalf("daemon serve exited with error: %v", err)
	}
}

func TestDoctorReadOnlyDiagnosticsNoEmptyDBAndNoSecretLeak(t *testing.T) {
	// 1. Fresh dir with config containing a secret API key, undownloaded local model,
	//    no LLM model, stale daemon.json, and NO memory.db yet.
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "local:multilingual-e5-small"
	cfg.Memory.LLMModel = ""
	cfg.Memory.Providers["openai"] = config.ProviderConfig{
		Type:    "openai",
		APIKey:  "test-example-api-key-never-leak-000000",
		Enabled: true,
	}
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}
	if err := daemon.WriteMeta(cfg.DaemonMetaPath(), daemon.Meta{
		PID:   999999,
		Addr:  "127.0.0.1:1",
		Token: "test-example-bearer-token-never-leak-000000",
	}); err != nil {
		t.Fatal(err)
	}

	var textOut, textErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "doctor"}, &textOut, &textErr); code != 0 {
		t.Fatalf("doctor text failed (%d): %s %s", code, textOut.String(), textErr.String())
	}
	// Must NEVER create memory.db when absent.
	if _, err := os.Stat(cfg.DBPath()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("doctor created memory.db as side effect: err=%v", err)
	}
	// Must NEVER leak API keys or daemon bearer tokens.
	combined := textOut.String() + textErr.String()
	if strings.Contains(combined, "test-example-api-key") || strings.Contains(combined, "test-example-bearer-token") {
		t.Fatalf("doctor leaked secret in text output:\n%s", combined)
	}
	for _, want := range []string{"multilingual-e5-small", "models download", "llm", "stale"} {
		if !strings.Contains(strings.ToLower(combined), strings.ToLower(want)) {
			t.Fatalf("doctor text missing %q:\n%s", want, combined)
		}
	}

	var jsonOut, jsonErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "doctor", "--json"}, &jsonOut, &jsonErr); code != 0 {
		t.Fatalf("doctor --json failed (%d): %s %s", code, jsonOut.String(), jsonErr.String())
	}
	if strings.Contains(jsonOut.String(), "test-example-api-key") || strings.Contains(jsonOut.String(), "test-example-bearer-token") {
		t.Fatalf("doctor --json leaked secret:\n%s", jsonOut.String())
	}
	var doc map[string]any
	if err := json.Unmarshal(jsonOut.Bytes(), &doc); err != nil {
		t.Fatalf("invalid doctor JSON: %v\n%s", err, jsonOut.String())
	}
	if doc["staleDaemonMeta"] != true || doc["embeddingReady"] != false || doc["llmReady"] != false {
		t.Fatalf("unexpected doctor diagnostic fields: %+v", doc)
	}

	// 2. Existing DB with stored model mismatch & unvectorized memory -> reports needsRebuild and withoutVectors.
	dir2 := t.TempDir()
	cfg2 := config.Default(dir2)
	cfg2.Memory.EmbeddingModel = "local:all-MiniLM-L6-v2"
	if err := config.Save(cfg2); err != nil {
		t.Fatal(err)
	}
	db2, err := store.Open(cfg2.DBPath())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db2.CreateMemory(context.Background(), store.CreateInput{Content: "Needs vector backfill"}, nil); err != nil {
		t.Fatal(err)
	}
	if err := db2.SetMeta(context.Background(), "embedding_model", "local:multilingual-e5-small"); err != nil {
		t.Fatal(err)
	}
	_ = db2.Close()

	var j2Out, j2Err bytes.Buffer
	if code := run([]string{"--data-dir", dir2, "doctor", "--json"}, &j2Out, &j2Err); code != 0 {
		t.Fatalf("doctor #2 failed (%d): %s %s", code, j2Out.String(), j2Err.String())
	}
	var doc2 map[string]any
	if err := json.Unmarshal(j2Out.Bytes(), &doc2); err != nil {
		t.Fatal(err)
	}
	if doc2["needsRebuild"] != true || doc2["withoutVectors"] != float64(1) {
		t.Fatalf("expected needsRebuild=true and withoutVectors=1, got %+v", doc2)
	}
}

func TestHumanReadableListSearchAndSleepPreviewOutput(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Default(dir)
	cfg.Memory.EmbeddingModel = "disabled"
	cfg.Memory.Sleep.LLMEnabled = false
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}

	// Add memories with project, agent, tags, durability, and an exact duplicate for sleep preview.
	for _, args := range [][]string{
		{"--data-dir", dir, "--direct", "add", "--project", "alpha-repo", "--agent", "tea", "--tag", "cli", "--tag", "go", "Prefer readable CLI badges"},
		{"--data-dir", dir, "--direct", "add", "--project", "alpha-repo", "--agent", "tea", "--tag", "cli", "Prefer   readable CLI badges"},
		{"--data-dir", dir, "--direct", "add", "--project", "beta-repo", "--durability", "temporary", "Temporary beta note on readable CLI"},
	} {
		var o, e bytes.Buffer
		if code := run(args, &o, &e); code != 0 {
			t.Fatalf("add %v failed: %s %s", args, o.String(), e.String())
		}
	}

	// Human list output must include project, agent, tags, and date.
	var listOut, listErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "--direct", "list"}, &listOut, &listErr); code != 0 {
		t.Fatalf("list failed: %s %s", listOut.String(), listErr.String())
	}
	for _, want := range []string{"project:alpha-repo", "agent:tea", "#cli", "#go", "Prefer readable CLI badges"} {
		if !strings.Contains(listOut.String(), want) {
			t.Fatalf("human list output missing %q:\n%s", want, listOut.String())
		}
	}

	// Human search output must include project match badge and tags.
	var searchOut, searchErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "--direct", "search", "--project", "alpha-repo", "readable CLI"}, &searchOut, &searchErr); code != 0 {
		t.Fatalf("search failed: %s %s", searchOut.String(), searchErr.String())
	}
	for _, want := range []string{"this project", "other project:beta-repo", "#cli", "temporary"} {
		if !strings.Contains(searchOut.String(), want) {
			t.Fatalf("human search output missing %q:\n%s", want, searchOut.String())
		}
	}

	// Human sleep preview output must list concrete archive proposal details (not just summary counts).
	var prevOut, prevErr bytes.Buffer
	if code := run([]string{"--data-dir", dir, "--direct", "sleep", "preview"}, &prevOut, &prevErr); code != 0 {
		t.Fatalf("sleep preview failed: %s %s", prevOut.String(), prevErr.String())
	}
	for _, want := range []string{"Archive proposals (1):", "exact_dup", "Prefer   readable CLI badges"} {
		if !strings.Contains(prevOut.String(), want) {
			t.Fatalf("human sleep preview missing %q:\n%s", want, prevOut.String())
		}
	}
}

func TestConfigSetRetrievalAndSummarizeKnobs(t *testing.T) {
	dir := t.TempDir()
	// Transient env overrides MUST NOT be persisted by disk-only config set.
	t.Setenv("TEA_MEMORY_LLM_MODEL", "openai:ephemeral-env-model")
	for _, args := range [][]string{
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "0"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "1"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "-0"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "0.35"},
		{"--data-dir", dir, "config", "set", "memory.maxRetrievedMemories", "1"},
		{"--data-dir", dir, "config", "set", "memory.maxRetrievedMemories", "20"},
		{"--data-dir", dir, "config", "set", "memory.maxRetrievedMemories", "3"},
		{"--data-dir", dir, "config", "set", "memory.autoRetrieve", "false"},
		{"--data-dir", dir, "config", "set", "memory.autoSummarize", "false"},
	} {
		var o, e bytes.Buffer
		if code := run(args, &o, &e); code != 0 {
			t.Fatalf("config set %v failed (%d): %s %s", args, code, o.String(), e.String())
		}
	}
	loaded, err := config.LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Memory.SimilarityThreshold != 0.35 || loaded.Memory.MaxRetrievedMemories != 3 ||
		loaded.Memory.AutoRetrieve || loaded.Memory.AutoSummarize {
		t.Fatalf("unexpected persisted config: %+v", loaded.Memory)
	}
	if loaded.Memory.LLMModel != "" {
		t.Fatalf("transient env override leaked to config.json: %q", loaded.Memory.LLMModel)
	}

	for _, bad := range [][]string{
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "1.5"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "-0.1"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "NaN"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "+Inf"},
		{"--data-dir", dir, "config", "set", "memory.similarityThreshold", "-Inf"},
		{"--data-dir", dir, "config", "set", "memory.maxRetrievedMemories", "0"},
		{"--data-dir", dir, "config", "set", "memory.maxRetrievedMemories", "21"},
		{"--data-dir", dir, "config", "set", "memory.autoSummarize", "maybe"},
	} {
		var o, e bytes.Buffer
		if code := run(bad, &o, &e); code == 0 {
			t.Fatalf("expected invalid config set %v to fail", bad)
		}
	}
}

func TestConfigSetRewriteKnobsFlagsAndDoctor(t *testing.T) {
	dir := t.TempDir()
	// Transient rewrite env overrides MUST NOT leak into config.json on config set.
	t.Setenv("TEA_MEMORY_REWRITE_MODEL", "openai:ephemeral-rewrite")
	t.Setenv("TEA_MEMORY_REWRITE_TIMEOUT_MS", "9000")

	for _, args := range [][]string{
		{"--data-dir", dir, "config", "set", "memory.queryRewriting", "true"},
		{"--data-dir", dir, "config", "set", "memory.rewriteModel", "openai:gpt-4o-mini"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "100"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "30000"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "4500"},
	} {
		var o, e bytes.Buffer
		if code := run(args, &o, &e); code != 0 {
			t.Fatalf("config set %v failed (%d): %s %s", args, code, o.String(), e.String())
		}
	}
	loaded, err := config.LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !loaded.Memory.QueryRewriting || loaded.Memory.RewriteModel != "openai:gpt-4o-mini" || loaded.Memory.RewriteTimeoutMs != 4500 {
		t.Fatalf("unexpected persisted rewrite config: %+v", loaded.Memory)
	}

	// Clearing rewriteModel to empty and setting "disabled" must both succeed.
	for _, val := range []string{"disabled", ""} {
		var o, e bytes.Buffer
		if code := run([]string{"--data-dir", dir, "config", "set", "memory.rewriteModel", val}, &o, &e); code != 0 {
			t.Fatalf("config set memory.rewriteModel %q failed: %s %s", val, o.String(), e.String())
		}
	}

	// Invalid rewriteModel / rewriteTimeoutMs values must be rejected.
	for _, bad := range [][]string{
		{"--data-dir", dir, "config", "set", "memory.rewriteModel", "no-colon-model"},
		{"--data-dir", dir, "config", "set", "memory.rewriteModel", ":missing-provider"},
		{"--data-dir", dir, "config", "set", "memory.rewriteModel", "openai:"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "99"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "30001"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "0"},
		{"--data-dir", dir, "config", "set", "memory.rewriteTimeoutMs", "fast"},
	} {
		var o, e bytes.Buffer
		if code := run(bad, &o, &e); code == 0 {
			t.Fatalf("expected invalid config set %v to fail", bad)
		}
	}

	// Mutually exclusive --rewrite and --no-rewrite flags must fail on both search and retrieve.
	for _, cmd := range []string{"search", "retrieve"} {
		var o, e bytes.Buffer
		if code := run([]string{"--data-dir", dir, "--direct", cmd, "--rewrite", "--no-rewrite", "hello"}, &o, &e); code == 0 {
			t.Fatalf("expected %s --rewrite --no-rewrite to fail", cmd)
		}
	}

	// doctor --json reports rewrite readiness, dedicated vs fallback model, and timeout.
	docDir := t.TempDir()
	t.Setenv("TEA_MEMORY_REWRITE_MODEL", "")
	t.Setenv("TEA_MEMORY_REWRITE_TIMEOUT_MS", "")
	t.Setenv("OPENAI_API_KEY", "test-doctor-key")
	cfg := config.Default(docDir)
	cfg.Memory.QueryRewriting = true
	cfg.Memory.RewriteModel = "openai:gpt-4o-mini"
	cfg.Memory.RewriteTimeoutMs = 4200
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}
	var docOut, docErr bytes.Buffer
	if code := run([]string{"--data-dir", docDir, "doctor", "--json"}, &docOut, &docErr); code != 0 {
		t.Fatalf("doctor failed: %s %s", docOut.String(), docErr.String())
	}
	var report map[string]any
	if err := json.Unmarshal(docOut.Bytes(), &report); err != nil {
		t.Fatalf("parse doctor JSON: %v", err)
	}
	if report["queryRewriting"] != true || report["rewriteReady"] != true ||
		report["rewriteModel"] != "openai:gpt-4o-mini" || int(report["rewriteTimeoutMs"].(float64)) != 4200 {
		t.Fatalf("unexpected doctor rewrite report: %+v", report)
	}

	// doctor --json with queryRewriting=true and rewriteModel="disabled" reports explicit disabled hint.
	cfg.Memory.LLMModel = "openai:gpt-4o"
	cfg.Memory.RewriteModel = "disabled"
	if err := config.Save(cfg); err != nil {
		t.Fatal(err)
	}
	var disOut, disErr bytes.Buffer
	if code := run([]string{"--data-dir", docDir, "doctor", "--json"}, &disOut, &disErr); code != 0 {
		t.Fatalf("doctor (disabled rewriteModel) failed: %s %s", disOut.String(), disErr.String())
	}
	if !strings.Contains(disOut.String(), `memory.rewriteModel is \"disabled\"`) {
		t.Fatalf("expected explicit disabled rewriteModel diagnostic, got:\n%s", disOut.String())
	}
}
