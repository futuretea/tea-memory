package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

const recommendedInitModelID = "multilingual-e5-small"

var (
	initStdin               io.Reader = os.Stdin
	isInteractiveTerminalFn           = defaultIsInteractiveTerminal
	downloadModelFn                   = func(ctx context.Context, runner *localembed.Runner, modelID string) error {
		return runner.Download(ctx, modelID)
	}
)

type initOptions struct {
	embeddingModel string
	localModelID   string
	downloadLocal  bool
	llmModel       string
	setLLM         bool
	reuseTeaAuth   bool
	setReuseAuth   bool
}

type initResult struct {
	ConfigPath       string         `json:"configPath"`
	DataDir          string         `json:"dataDir"`
	EmbeddingModel   string         `json:"embeddingModel"`
	LocalModelID     string         `json:"localModelId,omitempty"`
	Downloaded       bool           `json:"downloaded"`
	DownloadSkipped  bool           `json:"downloadSkipped,omitempty"`
	LLMModel         string         `json:"llmModel,omitempty"`
	LLMReady         bool           `json:"llmReady"`
	ReuseTeaAuth     bool           `json:"reuseTeaAuth"`
	NeedsRebuildHint bool           `json:"needsRebuildHint"`
	MCPConfig        map[string]any `json:"mcpConfig"`
	NextSteps        []string       `json:"nextSteps"`
}

func defaultIsInteractiveTerminal(in io.Reader, out io.Writer) bool {
	if strings.TrimSpace(os.Getenv("CI")) != "" || strings.EqualFold(strings.TrimSpace(os.Getenv("TERM")), "dumb") {
		return false
	}
	inFile, okIn := in.(*os.File)
	outFile, okOut := out.(*os.File)
	if !okIn || !okOut {
		return false
	}
	inInfo, err := inFile.Stat()
	if err != nil || inInfo.Mode()&os.ModeCharDevice == 0 {
		return false
	}
	outInfo, err := outFile.Stat()
	if err != nil || outInfo.Mode()&os.ModeCharDevice == 0 {
		return false
	}
	return true
}

func cmdInit(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	opts, fileCfg, err := resolveInitPlan(gf, cfg, args)
	if err != nil {
		return err
	}
	fileCfg.Memory.EmbeddingModel = opts.embeddingModel
	if opts.setLLM {
		fileCfg.Memory.LLMModel = opts.llmModel
	}
	if opts.setReuseAuth {
		fileCfg.ReuseTeaAuth = opts.reuseTeaAuth
	}
	if err := config.Save(fileCfg); err != nil {
		return err
	}

	downloaded, downloadSkipped, err := executeInitDownload(ctx, gf.stderr, fileCfg, opts)
	if err != nil {
		return err
	}
	effectiveCfg, err := config.Load(fileCfg.DataDir)
	if err != nil {
		effectiveCfg = fileCfg
	}
	_, llmErr := (&llm.Client{Cfg: func() *config.Config { return effectiveCfg }}).Resolve("")
	needsRebuildHint := detectInitRebuildHint(ctx, effectiveCfg, fileCfg.Memory.EmbeddingModel)

	res := buildInitResult(fileCfg, opts, downloaded, downloadSkipped, llmErr == nil, needsRebuildHint)
	if gf.asJSON {
		writeJSONOut(gf.stdout, res)
		return nil
	}
	printInitSummary(gf.stdout, res)
	return nil
}

func resolveInitPlan(gf *appFlags, cfg *config.Config, args []string) (initOptions, *config.Config, error) {
	fs := flag.NewFlagSet("init", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	modelFlag := fs.String("model", "", "Embedding model (multilingual-e5-small, all-MiniLM-L6-v2, paraphrase-multilingual-MiniLM-L12-v2, local:<id>, provider:model, or disabled)")
	llmFlag := fs.String("llm", "", "Optional LLM model (provider:model, or none/disabled to clear)")
	reuseFlag := fs.Bool("reuse-tea-auth", false, "Explicitly opt in to read-only ~/.tea/auth.json credentials")
	skipDownload := fs.Bool("skip-download", false, "Save configuration without downloading local embedding model")
	yesFlag := fs.Bool("yes", false, "Accept recommended defaults non-interactively")
	fs.BoolVar(yesFlag, "y", false, "Alias for --yes")
	if err := fs.Parse(args); err != nil {
		return initOptions{}, nil, err
	}
	if fs.NArg() > 0 {
		return initOptions{}, nil, fmt.Errorf("unexpected positional argument %q (usage: tea-memory init [--model ID] [--llm PROVIDER:MODEL] [--reuse-tea-auth] [--skip-download] [--yes])", fs.Arg(0))
	}
	visited := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })

	// Always mutate disk config via LoadFile so transient process env overrides are never persisted.
	fileCfg, err := config.LoadFile(cfg.DataDir)
	if err != nil {
		return initOptions{}, nil, err
	}
	_, cfgExistsErr := os.Stat(fileCfg.ConfigPath())
	configExisted := cfgExistsErr == nil

	hasExplicitSetup := visited["model"] || visited["llm"] || visited["reuse-tea-auth"]
	interactive := !gf.asJSON && !*yesFlag && !visited["y"] && !hasExplicitSetup && isInteractiveTerminalFn(initStdin, gf.stdout)
	if interactive {
		opts, err := runInitWizard(gf.stderr, initStdin, fileCfg, configExisted, *skipDownload)
		return opts, fileCfg, err
	}
	if !*yesFlag && !hasExplicitSetup {
		return initOptions{}, nil, errors.New("non-interactive terminal detected; pass --yes or explicit flags (e.g. `tea-memory init --model multilingual-e5-small --llm openai:gpt-4o-mini` or `tea-memory init --yes --skip-download`)")
	}
	opts, err := buildNonInteractiveInitOptions(fileCfg, configExisted, visited, *modelFlag, *llmFlag, *reuseFlag, *skipDownload, *yesFlag)
	return opts, fileCfg, err
}

func executeInitDownload(ctx context.Context, stderr io.Writer, fileCfg *config.Config, opts initOptions) (downloaded, skipped bool, err error) {
	if opts.localModelID == "" {
		return false, false, nil
	}
	if m, ok := localembed.Resolve(opts.localModelID); ok && localembed.IsDownloaded(fileCfg.ModelsDir(), m) {
		return true, false, nil
	}
	if !opts.downloadLocal {
		return false, true, nil
	}
	runner := localembed.NewRunner(fileCfg.ModelsDir())
	defer runner.Close()
	fmt.Fprintf(stderr, "Downloading local model %s...\n", opts.localModelID)
	if err := downloadModelFn(ctx, runner, opts.localModelID); err != nil {
		return false, false, fmt.Errorf("config saved to %s, but downloading %s failed: %w (retry with `tea-memory models download %s`)",
			fileCfg.ConfigPath(), opts.localModelID, err, opts.localModelID)
	}
	return true, false, nil
}

func buildNonInteractiveInitOptions(
	fileCfg *config.Config,
	configExisted bool,
	visited map[string]bool,
	modelFlag, llmFlag string,
	reuseFlag, skipDownload, yesFlag bool,
) (initOptions, error) {
	modelInput := modelFlag
	if !visited["model"] {
		if configExisted && strings.TrimSpace(fileCfg.Memory.EmbeddingModel) != "" {
			modelInput = fileCfg.Memory.EmbeddingModel
		} else {
			modelInput = recommendedInitModelID
		}
	}
	embSpec, localID, err := normalizeInitEmbeddingModel(modelInput)
	if err != nil {
		return initOptions{}, err
	}
	opts := initOptions{
		embeddingModel: embSpec,
		localModelID:   localID,
		// Only download automatically when the user explicitly passed --model or --yes;
		// updating --llm or --reuse-tea-auth alone must never trigger a silent model download.
		downloadLocal: localID != "" && !skipDownload && (yesFlag || visited["model"]),
	}
	if visited["llm"] {
		llmSpec, err := normalizeInitLLMModel(llmFlag)
		if err != nil {
			return initOptions{}, err
		}
		opts.llmModel = llmSpec
		opts.setLLM = true
	}
	if visited["reuse-tea-auth"] {
		opts.reuseTeaAuth = reuseFlag
		opts.setReuseAuth = true
	}
	return opts, nil
}

func normalizeInitEmbeddingModel(raw string) (spec, localModelID string, err error) {
	s := strings.TrimSpace(raw)
	if s == "" || strings.EqualFold(s, "disabled") || strings.EqualFold(s, "none") {
		return "disabled", "", nil
	}
	if pid, mid, ok := embeddings.ParseModelSpec(s); ok {
		pid, mid = strings.TrimSpace(pid), strings.TrimSpace(mid)
		if pid == "" || mid == "" {
			return "", "", fmt.Errorf("invalid embedding model %q (use a local model ID, provider:model, or disabled)", s)
		}
		if strings.EqualFold(pid, "local") || strings.EqualFold(pid, "__local__") {
			m, found := localembed.Resolve(mid)
			if !found {
				return "", "", fmt.Errorf("unknown local model %q (expected multilingual-e5-small, all-MiniLM-L6-v2, or paraphrase-multilingual-MiniLM-L12-v2)", mid)
			}
			return "local:" + m.ID, m.ID, nil
		}
		return pid + ":" + mid, "", nil
	}
	if m, found := localembed.Resolve(s); found {
		return "local:" + m.ID, m.ID, nil
	}
	return "", "", fmt.Errorf("invalid embedding model %q (use a local model ID, provider:model, or disabled)", s)
}

func normalizeInitLLMModel(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" || strings.EqualFold(s, "none") || strings.EqualFold(s, "disabled") {
		return "", nil
	}
	pid, mid, ok := embeddings.ParseModelSpec(s)
	pid, mid = strings.TrimSpace(pid), strings.TrimSpace(mid)
	if !ok || pid == "" || mid == "" {
		return "", fmt.Errorf("expected provider:model (e.g. openai:gpt-4o-mini) or 'none', got %q", s)
	}
	return pid + ":" + mid, nil
}

func canonicalLLMEnvStatus(providerID string) (envName string, set bool) {
	switch strings.ToLower(strings.TrimSpace(providerID)) {
	case "openai":
		return "OPENAI_API_KEY", strings.TrimSpace(os.Getenv("OPENAI_API_KEY")) != ""
	case "anthropic", "claude":
		return "ANTHROPIC_API_KEY", strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")) != ""
	case "google", "gemini":
		ok := strings.TrimSpace(os.Getenv("GOOGLE_API_KEY")) != "" || strings.TrimSpace(os.Getenv("GEMINI_API_KEY")) != ""
		return "GOOGLE_API_KEY", ok
	default:
		return "", false
	}
}

func detectInitRebuildHint(ctx context.Context, cfg *config.Config, activeModel string) bool {
	if activeModel == "" || activeModel == "disabled" {
		return false
	}
	if _, err := os.Stat(cfg.DBPath()); err != nil {
		return false
	}
	if cl := daemon.RunningClient(ctx, cfg); cl != nil {
		var st memory.ServiceStatus
		var stats store.Stats
		if cl.DoJSONWithTimeout(ctx, 2*time.Second, http.MethodGet, "/api/memories/status", nil, &st) == nil &&
			cl.DoJSONWithTimeout(ctx, 2*time.Second, http.MethodGet, "/api/memories/stats", nil, &stats) == nil {
			return st.NeedsRebuild || stats.WithoutVectors > 0 || (stats.Total > 0 && st.StoredEmbeddingModel != activeModel)
		}
	}
	db, err := store.Open(cfg.DBPath())
	if err != nil {
		return false
	}
	defer db.Close()
	stats, err := db.GetStats(ctx)
	if err != nil || stats.Total == 0 {
		return false
	}
	stored, _, err := db.GetMeta(ctx, "embedding_model")
	if err != nil {
		return false
	}
	return stored != activeModel || stats.WithoutVectors > 0
}

func buildInitResult(cfg *config.Config, opts initOptions, downloaded, downloadSkipped, llmReady, needsRebuildHint bool) initResult {
	steps := []string{}
	if downloadSkipped && opts.localModelID != "" {
		steps = append(steps, fmt.Sprintf("Download local embedding model: tea-memory models download %s", opts.localModelID))
	}
	if cfg.Memory.LLMModel != "" && !llmReady {
		pid, _, _ := embeddings.ParseModelSpec(cfg.Memory.LLMModel)
		if envName, _ := canonicalLLMEnvStatus(pid); envName != "" {
			steps = append(steps, fmt.Sprintf("Set %s in your shell (or run `tea-memory init --reuse-tea-auth` to opt in to ~/.tea/auth.json)", envName))
		} else {
			steps = append(steps, fmt.Sprintf("Add provider %q credentials or loopback baseURL in %s", pid, cfg.ConfigPath()))
		}
	}
	if needsRebuildHint {
		steps = append(steps, "Re-embed existing memories: tea-memory rebuild")
	}
	steps = append(steps, "Verify environment: tea-memory doctor")

	return initResult{
		ConfigPath:       cfg.ConfigPath(),
		DataDir:          cfg.DataDir,
		EmbeddingModel:   cfg.Memory.EmbeddingModel,
		LocalModelID:     opts.localModelID,
		Downloaded:       downloaded,
		DownloadSkipped:  downloadSkipped,
		LLMModel:         cfg.Memory.LLMModel,
		LLMReady:         llmReady,
		ReuseTeaAuth:     cfg.ReuseTeaAuth,
		NeedsRebuildHint: needsRebuildHint,
		MCPConfig: map[string]any{
			"mcpServers": map[string]any{
				"tea-memory": map[string]any{
					"command": "tea-memory",
					"args":    []string{"mcp"},
				},
			},
		},
		NextSteps: steps,
	}
}

func printInitSummary(out io.Writer, res initResult) {
	fmt.Fprintf(out, "Saved configuration to %s\n", res.ConfigPath)
	embState := res.EmbeddingModel
	if res.LocalModelID != "" {
		if res.Downloaded {
			embState += " (downloaded)"
		} else {
			embState += " (not downloaded yet)"
		}
	}
	fmt.Fprintf(out, "Embedding model: %s\n", embState)
	if res.LLMModel == "" {
		fmt.Fprintln(out, "LLM model:       not configured (auto-extraction & Layer 3 sleep skipped)")
	} else {
		readyText := "credentials missing"
		if res.LLMReady {
			readyText = "ready"
		}
		fmt.Fprintf(out, "LLM model:       %s (%s, reuseTeaAuth=%v)\n", res.LLMModel, readyText, res.ReuseTeaAuth)
	}
	fmt.Fprintln(out, "\nAgent integrations:")
	fmt.Fprintln(out, "  @futuretea/tea extension:")
	fmt.Fprintln(out, "    mkdir -p ~/.tea/extensions")
	fmt.Fprintln(out, "    ln -sf <path-to-tea-memory>/integrations/tea/tea-memory-ext.ts ~/.tea/extensions/tea-memory.ts")
	fmt.Fprintln(out, "  MCP clients (Claude Code / Codex / AGY / Cursor):")
	fmt.Fprintln(out, `    {"mcpServers":{"tea-memory":{"command":"tea-memory","args":["mcp"]}}}`)
	if len(res.NextSteps) > 0 {
		fmt.Fprintln(out, "\nNext steps:")
		for _, s := range res.NextSteps {
			fmt.Fprintf(out, "  - %s\n", s)
		}
	}
}
