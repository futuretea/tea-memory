package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

var version = "0.1.0-dev"

type appFlags struct {
	dataDir string
	asJSON  bool
	direct  bool
	stdout  io.Writer
	stderr  io.Writer
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// extractGlobalFlags pulls --json, --direct, and --data-dir from anywhere in
// args (before "--") so flags work both before and after subcommands.
func extractGlobalFlags(args []string, gf *appFlags) ([]string, error) {
	var rest []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			rest = append(rest, args[i:]...)
			break
		}
		switch {
		case a == "--json" || a == "-json":
			gf.asJSON = true
		case strings.HasPrefix(a, "--json=") || strings.HasPrefix(a, "-json="):
			val := a[strings.IndexByte(a, '=')+1:]
			b, err := strconv.ParseBool(val)
			if err != nil {
				return nil, fmt.Errorf("invalid boolean value %q for --json", val)
			}
			gf.asJSON = b
		case a == "--direct" || a == "-direct":
			gf.direct = true
		case strings.HasPrefix(a, "--direct=") || strings.HasPrefix(a, "-direct="):
			val := a[strings.IndexByte(a, '=')+1:]
			b, err := strconv.ParseBool(val)
			if err != nil {
				return nil, fmt.Errorf("invalid boolean value %q for --direct", val)
			}
			gf.direct = b
		case a == "--data-dir" || a == "-data-dir":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for %s", a)
			}
			i++
			gf.dataDir = args[i]
		case strings.HasPrefix(a, "--data-dir="):
			gf.dataDir = strings.TrimPrefix(a, "--data-dir=")
		case strings.HasPrefix(a, "-data-dir="):
			gf.dataDir = strings.TrimPrefix(a, "-data-dir=")
		default:
			rest = append(rest, a)
		}
	}
	return rest, nil
}

func run(args []string, stdout, stderr io.Writer) int {
	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	return runWithContext(sigCtx, args, stdout, stderr)
}

func runWithContext(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	gf := &appFlags{stdout: stdout, stderr: stderr}
	rest, err := extractGlobalFlags(args, gf)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}
	if len(rest) == 0 {
		printUsage(stderr)
		return 2
	}
	cmd, subArgs := rest[0], rest[1:]
	switch cmd {
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	case "version", "-v", "--version":
		if gf.asJSON {
			writeJSONOut(stdout, map[string]string{"version": version})
		} else {
			fmt.Fprintf(stdout, "tea-memory %s\n", version)
		}
		return 0
	}

	cfg, err := config.Load(gf.dataDir)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 1
	}

	if err := dispatch(ctx, gf, cfg, cmd, subArgs); err != nil {
		if gf.asJSON {
			writeJSONOut(stderr, map[string]string{"error": err.Error()})
		} else {
			fmt.Fprintf(stderr, "error: %v\n", err)
		}
		return 1
	}
	return 0
}

func dispatch(ctx context.Context, gf *appFlags, cfg *config.Config, cmd string, args []string) error {
	switch cmd {
	case "init":
		return cmdInit(ctx, gf, cfg, args)
	case "serve":
		return cmdServe(ctx, gf, cfg, args)
	case "daemon":
		return cmdDaemon(ctx, gf, cfg, args)
	case "config":
		return cmdConfig(gf, cfg, args)
	case "doctor":
		return cmdDoctor(ctx, gf, cfg)
	case "add":
		return cmdAdd(ctx, gf, cfg, args)
	case "search":
		return cmdSearch(ctx, gf, cfg, args)
	case "retrieve":
		return cmdRetrieve(ctx, gf, cfg, args)
	case "extract":
		return cmdExtract(ctx, gf, cfg, args)
	case "list":
		return cmdList(ctx, gf, cfg, args)
	case "get":
		return cmdGet(ctx, gf, cfg, args)
	case "update":
		return cmdUpdate(ctx, gf, cfg, args)
	case "delete":
		return cmdDelete(ctx, gf, cfg, args)
	case "clear":
		return cmdClear(ctx, gf, cfg, args)
	case "stats":
		return cmdStats(ctx, gf, cfg)
	case "status":
		return cmdStatus(ctx, gf, cfg)
	case "rebuild":
		return cmdRebuild(ctx, gf, cfg)
	case "archive":
		return cmdArchive(ctx, gf, cfg, args)
	case "sleep":
		return cmdSleep(ctx, gf, cfg, args)
	case "mcp":
		return cmdMCP(ctx, gf, cfg, args)
	case "models":
		return cmdModels(ctx, gf, cfg, args)
	default:
		return fmt.Errorf("unknown command %q (run `tea-memory help`)", cmd)
	}
}

func openService(cfgFn func() *config.Config) (*store.DB, *localembed.Runner, *memory.Service, error) {
	cfg := cfgFn()
	db, err := store.Open(cfg.DBPath())
	if err != nil {
		return nil, nil, nil, err
	}
	local := localembed.NewRunner(cfg.ModelsDir())
	emb := &embeddings.Client{
		Cfg:          cfgFn,
		Local:        local,
		AutoDownload: false,
	}
	svc := memory.NewService(db, cfgFn, emb)
	svc.LLM = &llm.Client{Cfg: cfgFn}
	return db, local, svc, nil
}

func openDirect(cfg *config.Config) (*store.DB, *localembed.Runner, *memory.Service, error) {
	return openService(func() *config.Config { return cfg })
}

func ensureClient(ctx context.Context, cfg *config.Config) (*daemon.Client, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	return daemon.EnsureRunning(ctx, cfg, exe)
}

func cmdServe(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	listenAddr := fs.String("listen", cfg.ListenAddr, "Loopback listen address (127.0.0.1:PORT)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := config.ValidateLoopbackAddr(*listenAddr); err != nil {
		return err
	}
	liveCfg, err := config.NewLive(cfg.DataDir)
	if err != nil {
		return err
	}
	lock, err := daemon.AcquireLock(cfg.DaemonLockPath())
	if err != nil {
		return err
	}
	defer lock.Release()

	db, local, svc, err := openService(liveCfg.Get)
	if err != nil {
		return err
	}
	defer func() {
		svc.Close()
		local.Close()
		_ = db.Close()
	}()

	ln, err := daemon.Listen(*listenAddr)
	if err != nil {
		return err
	}
	defer ln.Close()

	token, err := daemon.GenerateToken()
	if err != nil {
		return err
	}
	meta := daemon.Meta{
		PID:       os.Getpid(),
		Addr:      ln.Addr().String(),
		Token:     token,
		Version:   version,
		StartedAt: time.Now().UTC().Format(time.RFC3339),
	}
	if err := daemon.WriteMeta(cfg.DaemonMetaPath(), meta); err != nil {
		return err
	}
	defer func() {
		if cur, err := daemon.ReadMeta(cfg.DaemonMetaPath()); err == nil && cur.PID == meta.PID {
			_ = os.Remove(cfg.DaemonMetaPath())
		}
	}()

	sigCtx, stop := signal.NotifyContext(ctx, syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	serveCtx, cancelServe := context.WithCancel(sigCtx)
	defer cancelServe()

	srv := &daemon.Server{
		Cfg:        liveCfg.Get,
		Svc:        svc,
		Local:      local,
		Token:      token,
		Version:    version,
		OnShutdown: cancelServe,
	}

	go svc.RunSleepScheduler(serveCtx)

	fmt.Fprintf(gf.stderr, "tea-memory daemon listening on http://%s (pid=%d)\n", meta.Addr, meta.PID)
	return srv.Serve(serveCtx, ln)
}

func writeJSONOut(w io.Writer, v any) {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, strings.TrimSpace(`
tea-memory — Local semantic memory engine (CLI + loopback daemon)

Usage:
  tea-memory [--data-dir DIR] [--json] [--direct] <command> [args...]

Commands:
  add <content>         Store a new memory (redacts secrets; falls back cleanly without embeddings)
  search <query>        Semantic vector search with automatic CJK lexical fallback
  retrieve <message>    Retrieve and format turn prompt context (optional query rewrite)
  extract               Extract memories from conversation turns (with LLM dedup)
  list                  List memories newest first
  get <id>              Show a single memory by ID
  update <id> <text>    Update memory content
  delete <id>           Delete a single memory
  clear --yes           Clear memories (all or scoped by --project/--agent/--thread/--user)
  stats                 Show memory, vector, and archive statistics
  status                Show service readiness and embedding alignment
  rebuild               Rebuild all stored embeddings using active embedding model
  archive list|restore  Inspect or restore soft-deleted memories
  sleep status|run|preview|cancel|runs  Run or inspect daily 3-layer sleep consolidation
  mcp [--transport stdio|http]          Run MCP JSON-RPC 2.0 server for cross-agent clients
  models list|download|delete  Manage curated local ONNX embedding models
  config show|set       Inspect sanitized config or update settings
  init                  Guided setup for local embedding model, optional LLM, and agent integration
  doctor                Check environment, permissions, models, LLM, and daemon health
  daemon status|stop|restart  Inspect, gracefully stop, or restart the background daemon
  serve                 Run loopback HTTP daemon in foreground
  version               Print version
`)+"\n")
}
