package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestInitNonInteractiveGuardsAndFlagFlows(t *testing.T) {
	origInteractive := isInteractiveTerminalFn
	origDownload := downloadModelFn
	t.Cleanup(func() {
		isInteractiveTerminalFn = origInteractive
		downloadModelFn = origDownload
	})
	isInteractiveTerminalFn = func(io.Reader, io.Writer) bool { return false }

	var downloadCalls atomic.Int32
	var lastModel string
	downloadModelFn = func(_ context.Context, _ *localembed.Runner, modelID string) error {
		downloadCalls.Add(1)
		lastModel = modelID
		return nil
	}

	// 1. Bare `tea-memory init` in non-TTY must fail fast without writing config or downloading.
	dir := t.TempDir()
	var out, errBuf bytes.Buffer
	if code := run([]string{"--data-dir", dir, "init"}, &out, &errBuf); code == 0 {
		t.Fatalf("expected non-interactive bare init to fail, stdout=%s stderr=%s", out.String(), errBuf.String())
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("failed bare init must not write config.json: err=%v", err)
	}
	if downloadCalls.Load() != 0 {
		t.Fatalf("failed bare init must not download models, got %d calls", downloadCalls.Load())
	}

	// 2. `--yes` on fresh dir picks multilingual-e5-small, triggers explicit download, keeps reuseTeaAuth=false, never creates empty DB.
	out.Reset()
	errBuf.Reset()
	t.Setenv("TEA_MEMORY_REUSE_TEA_AUTH", "1") // Transient env override must NOT be persisted to config.json!
	if code := run([]string{"--data-dir", dir, "init", "--yes", "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("init --yes --json failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	if downloadCalls.Load() != 1 || lastModel != "multilingual-e5-small" {
		t.Fatalf("expected 1 download of multilingual-e5-small, got calls=%d model=%q", downloadCalls.Load(), lastModel)
	}
	if _, err := os.Stat(filepath.Join(dir, "memory.db")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("init must never create empty memory.db: err=%v", err)
	}
	persisted, err := config.LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if persisted.Memory.EmbeddingModel != "local:multilingual-e5-small" || persisted.ReuseTeaAuth {
		t.Fatalf("unexpected persisted config (env leaked?): %+v", persisted)
	}
	var res initResult
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("invalid init --json output: %v\n%s", err, out.String())
	}
	if !res.Downloaded || res.EmbeddingModel != "local:multilingual-e5-small" || res.MCPConfig == nil {
		t.Fatalf("unexpected initResult: %+v", res)
	}

	// 3. Explicit flags with --skip-download, --model all-MiniLM-L6-v2, --llm, --reuse-tea-auth.
	dir2 := t.TempDir()
	downloadCalls.Store(0)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{
		"--data-dir", dir2, "init",
		"--model", "all-MiniLM-L6-v2",
		"--llm", "openai:gpt-4o-mini",
		"--reuse-tea-auth",
		"--skip-download",
	}, &out, &errBuf); code != 0 {
		t.Fatalf("init with explicit flags failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	if downloadCalls.Load() != 0 {
		t.Fatalf("--skip-download must not download models, got %d calls", downloadCalls.Load())
	}
	persisted2, err := config.LoadFile(dir2)
	if err != nil {
		t.Fatal(err)
	}
	if persisted2.Memory.EmbeddingModel != "local:all-MiniLM-L6-v2" ||
		persisted2.Memory.LLMModel != "openai:gpt-4o-mini" ||
		!persisted2.ReuseTeaAuth {
		t.Fatalf("unexpected persisted2 config: %+v", persisted2)
	}
	for _, want := range []string{"tea-memory-ext.ts", "mcpServers", "models download all-MiniLM-L6-v2", "tea-memory doctor"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("init summary missing %q:\n%s", want, out.String())
		}
	}

	// 4. Invalid model spec fails without mutating config.
	dir3 := t.TempDir()
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"--data-dir", dir3, "init", "--model", "local:does-not-exist"}, &out, &errBuf); code == 0 {
		t.Fatal("expected unknown local model to fail")
	}
	if _, err := os.Stat(filepath.Join(dir3, "config.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("invalid model must not save config.json: err=%v", err)
	}

	// 5. Partial updates (--reuse-tea-auth, --reuse-tea-auth=false, --llm alone) MUST NOT silently download local models.
	dir4 := t.TempDir()
	downloadCalls.Store(0)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"--data-dir", dir4, "init", "--llm", " openai : gpt-4o-mini "}, &out, &errBuf); code != 0 {
		t.Fatalf("init --llm alone failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	if downloadCalls.Load() != 0 {
		t.Fatalf("init --llm alone must not silently download models, got %d calls", downloadCalls.Load())
	}
	cfg4, err := config.LoadFile(dir4)
	if err != nil {
		t.Fatal(err)
	}
	if cfg4.Memory.LLMModel != "openai:gpt-4o-mini" {
		t.Fatalf("expected trimmed llmModel openai:gpt-4o-mini, got %q", cfg4.Memory.LLMModel)
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"--data-dir", dir4, "init", "--reuse-tea-auth"}, &out, &errBuf); code != 0 {
		t.Fatalf("init --reuse-tea-auth failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	if downloadCalls.Load() != 0 {
		t.Fatalf("init --reuse-tea-auth must not silently download models, got %d calls", downloadCalls.Load())
	}
	cfg4, _ = config.LoadFile(dir4)
	if !cfg4.ReuseTeaAuth {
		t.Fatal("expected reuseTeaAuth=true after init --reuse-tea-auth")
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"--data-dir", dir4, "init", "--reuse-tea-auth=false"}, &out, &errBuf); code != 0 {
		t.Fatalf("init --reuse-tea-auth=false failed (%d): %s %s", code, out.String(), errBuf.String())
	}
	if downloadCalls.Load() != 0 {
		t.Fatalf("init --reuse-tea-auth=false must not silently download models, got %d calls", downloadCalls.Load())
	}
	cfg4, _ = config.LoadFile(dir4)
	if cfg4.ReuseTeaAuth {
		t.Fatal("expected reuseTeaAuth=false after init --reuse-tea-auth=false")
	}
}

func TestInitInteractiveWizardAndRebuildHint(t *testing.T) {
	origInteractive := isInteractiveTerminalFn
	origStdin := initStdin
	origDownload := downloadModelFn
	t.Cleanup(func() {
		isInteractiveTerminalFn = origInteractive
		initStdin = origStdin
		downloadModelFn = origDownload
	})
	isInteractiveTerminalFn = func(io.Reader, io.Writer) bool { return true }

	var downloaded []string
	downloadModelFn = func(_ context.Context, _ *localembed.Runner, modelID string) error {
		downloaded = append(downloaded, modelID)
		return nil
	}

	// Pre-populate DB with an old embedding model to verify rebuild hint without creating extra side effects.
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.CreateMemory(context.Background(), store.CreateInput{Content: "Existing memory"}, nil); err != nil {
		t.Fatal(err)
	}
	if err := db.SetMeta(context.Background(), "embedding_model", "local:all-MiniLM-L6-v2"); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	// Clear OPENAI_API_KEY in test env so Step 2 explicitly asks about opt-in reuseTeaAuth.
	t.Setenv("OPENAI_API_KEY", "")
	// Wizard answers:
	// 1) Choose "1" (multilingual-e5-small)
	// 2) Download now? "n" (explicitly decline)
	// 3) LLM model: "openai:gpt-4o-mini"
	// 4) Opt in to ~/.tea/auth.json? "n" (stay false!)
	initStdin = strings.NewReader("1\nn\nopenai:gpt-4o-mini\nn\n")

	var out, errBuf bytes.Buffer
	if code := run([]string{"--data-dir", dir, "init"}, &out, &errBuf); code != 0 {
		t.Fatalf("interactive init failed (%d): stdout=%s stderr=%s", code, out.String(), errBuf.String())
	}
	if len(downloaded) != 0 {
		t.Fatalf("declining download in wizard must not download, got %v", downloaded)
	}
	persisted, err := config.LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if persisted.Memory.EmbeddingModel != "local:multilingual-e5-small" ||
		persisted.Memory.LLMModel != "openai:gpt-4o-mini" ||
		persisted.ReuseTeaAuth {
		t.Fatalf("unexpected wizard persisted config: %+v", persisted)
	}
	for _, want := range []string{"tea-memory rebuild", "OPENAI_API_KEY", "models download multilingual-e5-small"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("interactive init summary missing %q:\n%s", want, out.String())
		}
	}

	// EOF mid-wizard must cancel cleanly without modifying config.
	dirEOF := t.TempDir()
	initStdin = strings.NewReader("")
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"--data-dir", dirEOF, "init"}, &out, &errBuf); code == 0 {
		t.Fatal("expected EOF in wizard to return non-zero")
	}
	if _, err := os.Stat(filepath.Join(dirEOF, "config.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("cancelled wizard must not write config.json: err=%v", err)
	}

	// Interactive opt-in path: choose lightweight English model (2), accept download (y), configure LLM, opt in to reuseTeaAuth (y).
	dirOptIn := t.TempDir()
	downloaded = nil
	initStdin = strings.NewReader("2\ny\nopenai:gpt-4o-mini\ny\n")
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"--data-dir", dirOptIn, "init"}, &out, &errBuf); code != 0 {
		t.Fatalf("interactive opt-in init failed (%d): stdout=%s stderr=%s", code, out.String(), errBuf.String())
	}
	if len(downloaded) != 1 || downloaded[0] != "all-MiniLM-L6-v2" {
		t.Fatalf("expected all-MiniLM-L6-v2 downloaded, got %v", downloaded)
	}
	st, err := os.Stat(filepath.Join(dirOptIn, "config.json"))
	if err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("expected 0600 config.json, got mode=%v err=%v", st.Mode().Perm(), err)
	}
	optInCfg, err := config.LoadFile(dirOptIn)
	if err != nil {
		t.Fatal(err)
	}
	if optInCfg.Memory.EmbeddingModel != "local:all-MiniLM-L6-v2" || optInCfg.Memory.LLMModel != "openai:gpt-4o-mini" || !optInCfg.ReuseTeaAuth {
		t.Fatalf("unexpected opt-in config: %+v", optInCfg)
	}
}
