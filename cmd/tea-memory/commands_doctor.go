package main

import (
	"context"
	"errors"
	"fmt"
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

type doctorCheck struct {
	Name    string `json:"name"`
	Status  string `json:"status"` // ok | warn | fail
	Summary string `json:"summary"`
	Hint    string `json:"hint,omitempty"`
}

func cmdDoctor(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	runner := localembed.NewRunner(cfg.ModelsDir())
	defer runner.Close()

	cl, daemonState, daemonAddr, staleMeta, daemonChk := doctorDaemon(ctx, cfg)
	var daemonSt *memory.ServiceStatus
	var daemonStErr error
	if cl != nil {
		daemonSt, daemonStErr = fetchDaemonStatus(ctx, cl)
	}
	var extractHealth *memory.ExtractHealth
	if daemonSt != nil {
		extractHealth = daemonSt.ExtractHealth
	}
	activeEmbed, embeddingReady, embChk := doctorEmbeddings(cfg, runner)
	dbExists, storedEmbed, needsRebuild, withoutVecs, storeChk := doctorStorage(ctx, cfg, cl, daemonSt, daemonStErr, activeEmbed, embeddingReady)
	llmReady, llmModel, llmChk := doctorLLM(cfg, extractHealth)
	rewriteReady, rewriteModel, rewriteChk := doctorRewrite(cfg)

	checks := []doctorCheck{daemonChk, embChk, storeChk, llmChk}
	if rewriteChk != nil {
		checks = append(checks, *rewriteChk)
	}
	report := map[string]any{
		"version":              version,
		"dataDir":              cfg.DataDir,
		"dbExists":             dbExists,
		"listenAddr":           cfg.ListenAddr,
		"reuseTeaAuth":         cfg.ReuseTeaAuth,
		"daemonRunning":        cl != nil,
		"daemonState":          daemonState,
		"daemonAddr":           daemonAddr,
		"staleDaemonMeta":      staleMeta,
		"embeddingReady":       embeddingReady,
		"activeEmbeddingModel": activeEmbed,
		"storedEmbeddingModel": storedEmbed,
		"needsRebuild":         needsRebuild,
		"withoutVectors":       withoutVecs,
		"llmReady":             llmReady,
		"llmModel":             llmModel,
		"queryRewriting":       cfg.Memory.QueryRewriting,
		"rewriteReady":         rewriteReady,
		"rewriteModel":         rewriteModel,
		"rewriteTimeoutMs":     cfg.Memory.RewriteTimeoutMs,
		"localModels":          runner.ListModels(),
		"checks":               checks,
	}
	if extractHealth != nil {
		report["extractHealth"] = extractHealth
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, report)
		return nil
	}
	fmt.Fprintf(gf.stdout, "tea-memory %s\nDataDir: %s (db=%v)\nListenAddr: %s (daemon=%s)\nReuseTeaAuth: %v\n",
		version, cfg.DataDir, dbExists, cfg.ListenAddr, daemonState, cfg.ReuseTeaAuth)
	for _, c := range checks {
		fmt.Fprintf(gf.stdout, "[%s] %s: %s\n", c.Status, c.Name, c.Summary)
		if c.Hint != "" {
			fmt.Fprintf(gf.stdout, "     -> %s\n", c.Hint)
		}
	}
	return nil
}

func doctorDaemon(ctx context.Context, cfg *config.Config) (cl *daemon.Client, state, addr string, staleMeta bool, chk doctorCheck) {
	cl = daemon.RunningClient(ctx, cfg)
	meta, metaErr := daemon.ReadMeta(cfg.DaemonMetaPath())
	metaExists := metaErr == nil
	if !metaExists {
		_, statErr := os.Stat(cfg.DaemonMetaPath())
		metaExists = statErr == nil
	}
	lockHeld, _ := daemon.IsLockHeld(cfg.DaemonLockPath())
	staleMeta = cl == nil && !lockHeld && metaExists

	switch {
	case cl != nil:
		state = "running"
		if meta != nil {
			addr = meta.Addr
		}
		chk = doctorCheck{Name: "daemon", Status: "ok", Summary: fmt.Sprintf("running on http://%s", addr)}
	case lockHeld:
		state = "stopping"
		chk = doctorCheck{
			Name:    "daemon",
			Status:  "warn",
			Summary: "daemon lock held while HTTP unavailable (starting or stopping)",
			Hint:    "run `tea-memory daemon status` to inspect",
		}
	case staleMeta:
		state = "stopped"
		chk = doctorCheck{
			Name:    "daemon",
			Status:  "warn",
			Summary: "stopped with stale daemon.json metadata",
			Hint:    "run `tea-memory daemon restart` or any CLI command to start fresh",
		}
	default:
		state = "stopped"
		chk = doctorCheck{Name: "daemon", Status: "ok", Summary: "stopped (starts lazily on demand)"}
	}
	return cl, state, addr, staleMeta, chk
}

func doctorEmbeddings(cfg *config.Config, runner *localembed.Runner) (active string, ready bool, chk doctorCheck) {
	embClient := &embeddings.Client{Cfg: func() *config.Config { return cfg }, Local: runner}
	p, err := embClient.Resolve()
	if err != nil || p == nil {
		spec := strings.TrimSpace(cfg.Memory.EmbeddingModel)
		if strings.EqualFold(spec, "disabled") || strings.EqualFold(spec, "none") {
			return "", false, doctorCheck{
				Name:    "embeddings",
				Status:  "warn",
				Summary: "disabled (CJK lexical fallback only)",
				Hint:    "run `tea-memory models download multilingual-e5-small` and `tea-memory config set memory.embeddingModel local:multilingual-e5-small`",
			}
		}
		return "", false, doctorCheck{
			Name:    "embeddings",
			Status:  "warn",
			Summary: fmt.Sprintf("unavailable (%v; lexical fallback active)", err),
			Hint:    "check memory.embeddingModel/providers in config.json or run `tea-memory models list`",
		}
	}
	active = p.Type + ":" + p.Model
	if p.Type != "local" {
		return active, true, doctorCheck{
			Name:    "embeddings",
			Status:  "ok",
			Summary: fmt.Sprintf("%s (config ready; remote liveness not probed)", active),
		}
	}
	m, ok := localembed.Resolve(p.Model)
	if !ok {
		return active, false, doctorCheck{
			Name:    "embeddings",
			Status:  "warn",
			Summary: fmt.Sprintf("unknown local embedding model %q", p.Model),
			Hint:    "run `tea-memory models list` and `tea-memory config set memory.embeddingModel local:multilingual-e5-small`",
		}
	}
	if !localembed.IsDownloaded(cfg.ModelsDir(), m) {
		return active, false, doctorCheck{
			Name:    "embeddings",
			Status:  "warn",
			Summary: fmt.Sprintf("local model %s is not downloaded (lexical fallback active)", m.ID),
			Hint:    fmt.Sprintf("run `tea-memory models download %s` (or `multilingual-e5-small` for CJK)", m.ID),
		}
	}
	return active, true, doctorCheck{Name: "embeddings", Status: "ok", Summary: fmt.Sprintf("%s (downloaded)", active)}
}

func fetchDaemonStatus(ctx context.Context, cl *daemon.Client) (*memory.ServiceStatus, error) {
	var st memory.ServiceStatus
	if err := cl.DoJSONWithTimeout(ctx, 2*time.Second, http.MethodGet, "/api/memories/status", nil, &st); err != nil {
		return nil, err
	}
	return &st, nil
}

func doctorStorageOffline(ctx context.Context, cfg *config.Config) (storedEmbed string, stats store.Stats, failChk *doctorCheck) {
	db, err := store.Open(cfg.DBPath())
	if err != nil {
		return "", stats, &doctorCheck{
			Name:    "storage",
			Status:  "fail",
			Summary: fmt.Sprintf("failed to open sqlite database: %v", err),
			Hint:    "verify memory.db is readable and not corrupted",
		}
	}
	defer db.Close()
	if s, ok, err := db.GetMeta(ctx, "embedding_model"); err != nil {
		return "", stats, &doctorCheck{
			Name:    "storage",
			Status:  "fail",
			Summary: fmt.Sprintf("failed to read database metadata: %v", err),
			Hint:    "verify memory.db integrity",
		}
	} else if ok {
		storedEmbed = s
	}
	st, err := db.GetStats(ctx)
	if err != nil {
		return "", stats, &doctorCheck{
			Name:    "storage",
			Status:  "fail",
			Summary: fmt.Sprintf("failed to query database stats: %v", err),
			Hint:    "verify memory.db integrity",
		}
	}
	return storedEmbed, *st, nil
}

func doctorStorage(ctx context.Context, cfg *config.Config, cl *daemon.Client, daemonSt *memory.ServiceStatus, daemonStErr error, activeEmbed string, embeddingReady bool) (dbExists bool, storedEmbed string, needsRebuild bool, withoutVecs int, chk doctorCheck) {
	if _, err := os.Stat(cfg.DBPath()); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, "", false, 0, doctorCheck{
				Name:    "storage",
				Status:  "ok",
				Summary: "not initialized yet (created on first add)",
			}
		}
		return false, "", false, 0, doctorCheck{
			Name:    "storage",
			Status:  "fail",
			Summary: fmt.Sprintf("failed to inspect database path: %v", err),
			Hint:    "check filesystem permissions on dataDir and memory.db",
		}
	}
	dbExists = true
	var stats store.Stats
	if cl != nil {
		if daemonStErr != nil || daemonSt == nil {
			return dbExists, "", false, 0, doctorCheck{
				Name:    "storage",
				Status:  "fail",
				Summary: fmt.Sprintf("failed to query daemon status: %v", daemonStErr),
				Hint:    "check daemon.log or run `tea-memory daemon restart`",
			}
		}
		if err := cl.DoJSONWithTimeout(ctx, 2*time.Second, http.MethodGet, "/api/memories/stats", nil, &stats); err != nil {
			return dbExists, "", false, 0, doctorCheck{
				Name:    "storage",
				Status:  "fail",
				Summary: fmt.Sprintf("failed to query daemon stats: %v", err),
				Hint:    "check daemon.log or run `tea-memory daemon restart`",
			}
		}
		storedEmbed = daemonSt.StoredEmbeddingModel
		needsRebuild = daemonSt.NeedsRebuild
	} else {
		var failChk *doctorCheck
		storedEmbed, stats, failChk = doctorStorageOffline(ctx, cfg)
		if failChk != nil {
			return dbExists, "", false, 0, *failChk
		}
		needsRebuild = stats.Total > 0 && activeEmbed != "" && storedEmbed != activeEmbed
	}

	withoutVecs = stats.WithoutVectors
	switch {
	case needsRebuild:
		chk = doctorCheck{
			Name:    "vectors",
			Status:  "warn",
			Summary: fmt.Sprintf("model mismatch (stored=%q active=%q, %d without vectors)", storedEmbed, activeEmbed, withoutVecs),
			Hint:    "run `tea-memory rebuild`",
		}
	case withoutVecs > 0 && embeddingReady:
		chk = doctorCheck{
			Name:    "vectors",
			Status:  "warn",
			Summary: fmt.Sprintf("%d of %d memories lack vectors", withoutVecs, stats.Total),
			Hint:    "run `tea-memory rebuild` (or run a search to trigger background backfill)",
		}
	default:
		chk = doctorCheck{
			Name:    "storage",
			Status:  "ok",
			Summary: fmt.Sprintf("%d memories (%d with vectors, %d without, %d archived)", stats.Total, stats.WithVectors, withoutVecs, stats.ArchiveTotal),
		}
	}
	return dbExists, storedEmbed, needsRebuild, withoutVecs, chk
}

func doctorLLM(cfg *config.Config, extractHealth *memory.ExtractHealth) (ready bool, model string, chk doctorCheck) {
	llmClient := &llm.Client{Cfg: func() *config.Config { return cfg }}
	rm, err := llmClient.Resolve("")
	if err == nil && rm != nil {
		model = rm.ProviderID + ":" + rm.Model
		if extractHealth != nil && extractHealth.ConsecutiveErrors > 0 {
			summary := fmt.Sprintf("%s (config ready, but last %d extraction(s) failed: %s)", model, extractHealth.ConsecutiveErrors, extractHealth.LastError)
			if extractHealth.Model != "" && extractHealth.Model != model {
				summary = fmt.Sprintf("%s (config ready, but daemon's last %d extraction(s) on %s failed: %s)", model, extractHealth.ConsecutiveErrors, extractHealth.Model, extractHealth.LastError)
			}
			return true, model, doctorCheck{
				Name:    "llm",
				Status:  "warn",
				Summary: summary,
				Hint:    "verify API key, model name, and network reachability; failure count clears on the next successful extraction",
			}
		}
		return true, model, doctorCheck{
			Name:    "llm",
			Status:  "ok",
			Summary: fmt.Sprintf("%s (config ready; remote liveness not probed)", model),
		}
	}
	skipped := "extraction and Layer 3 sleep skipped"
	if cfg.Memory.QueryRewriting && strings.TrimSpace(cfg.Memory.RewriteModel) == "" {
		skipped = "extraction/query rewrite/Layer 3 sleep skipped"
	}
	return false, "", doctorCheck{
		Name:    "llm",
		Status:  "warn",
		Summary: fmt.Sprintf("not ready (%v; %s)", err, skipped),
		Hint:    "run `tea-memory config set memory.llmModel <provider:model>` and supply provider credentials",
	}
}

func doctorRewrite(cfg *config.Config) (ready bool, model string, chk *doctorCheck) {
	spec := strings.TrimSpace(cfg.Memory.RewriteModel)
	llmClient := &llm.Client{Cfg: func() *config.Config { return cfg }}
	rm, err := llmClient.Resolve(spec)
	if err == nil && rm != nil {
		model = rm.ProviderID + ":" + rm.Model
		ready = true
	}
	if !cfg.Memory.QueryRewriting {
		if spec != "" && !strings.EqualFold(spec, "disabled") && !strings.EqualFold(spec, "none") && !ready {
			return false, "", &doctorCheck{
				Name:    "rewrite",
				Status:  "warn",
				Summary: fmt.Sprintf("queryRewriting is off, and configured rewriteModel %q is not ready (%v)", spec, err),
				Hint:    "fix memory.rewriteModel/providers or clear it via `tea-memory config set memory.rewriteModel \"\"`",
			}
		}
		return ready, model, nil
	}
	if ready {
		origin := "dedicated"
		if spec == "" {
			origin = "fallback to memory.llmModel"
		}
		return true, model, &doctorCheck{
			Name:    "rewrite",
			Status:  "ok",
			Summary: fmt.Sprintf("%s (%s, timeout=%dms; remote liveness not probed)", model, origin, cfg.Memory.RewriteTimeoutMs),
		}
	}
	if strings.EqualFold(spec, "disabled") || strings.EqualFold(spec, "none") {
		return false, "", &doctorCheck{
			Name:    "rewrite",
			Status:  "warn",
			Summary: fmt.Sprintf("enabled, but memory.rewriteModel is %q (falls back to original query)", spec),
			Hint:    `clear memory.rewriteModel via ` + "`tea-memory config set memory.rewriteModel \"\"`" + ` to inherit memory.llmModel, set a dedicated provider:model, or disable memory.queryRewriting`,
		}
	}
	return false, "", &doctorCheck{
		Name:    "rewrite",
		Status:  "warn",
		Summary: fmt.Sprintf("enabled, but rewrite model not ready (%v; falls back to original query)", err),
		Hint:    "run `tea-memory config set memory.rewriteModel <provider:model>` (or set `memory.llmModel`)",
	}
}
