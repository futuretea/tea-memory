package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/mcp"
)

func cmdMCP(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("mcp", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	transport := fs.String("transport", "stdio", "MCP transport: stdio or http")
	listenAddr := fs.String("listen", "127.0.0.1:23102", "Loopback address when --transport http")
	token := fs.String("token", strings.TrimSpace(os.Getenv("TEA_MEMORY_MCP_TOKEN")), "Bearer token for HTTP MCP (if omitted, generates 0600 mcp.json metadata)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	srv := &mcp.Server{Backend: b, Version: version}
	switch strings.ToLower(strings.TrimSpace(*transport)) {
	case "stdio":
		return srv.ServeStdio(ctx, os.Stdin, gf.stdout)
	case "http":
		if err := config.ValidateLoopbackAddr(*listenAddr); err != nil {
			return err
		}
		tok := strings.TrimSpace(*token)
		generated := false
		if tok == "" {
			var err error
			tok, err = daemon.GenerateToken()
			if err != nil {
				return err
			}
			generated = true
		}
		srv.Token = tok
		ln, err := daemon.Listen(*listenAddr)
		if err != nil {
			return err
		}
		defer ln.Close()

		metaPath := filepath.Join(cfg.DataDir, "mcp.json")
		if generated {
			meta := daemon.Meta{
				PID:       os.Getpid(),
				Addr:      ln.Addr().String(),
				Token:     tok,
				StartedAt: time.Now().UTC().Format(time.RFC3339),
			}
			if err := daemon.WriteMeta(metaPath, meta); err != nil {
				return err
			}
			defer func() {
				if cur, err := daemon.ReadMeta(metaPath); err == nil && cur.PID == meta.PID {
					_ = os.Remove(metaPath)
				}
			}()
		}

		httpSrv := &http.Server{
			Handler:           srv.HTTPHandler(),
			ReadHeaderTimeout: 10 * time.Second,
		}
		errCh := make(chan error, 1)
		go func() {
			if err := httpSrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
				errCh <- err
				return
			}
			errCh <- nil
		}()
		if generated {
			fmt.Fprintf(gf.stderr, "tea-memory MCP HTTP listening on http://%s/mcp (auth metadata: %s)\n", ln.Addr().String(), metaPath)
		} else {
			fmt.Fprintf(gf.stderr, "tea-memory MCP HTTP listening on http://%s/mcp\n", ln.Addr().String())
		}
		select {
		case <-ctx.Done():
			shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = httpSrv.Shutdown(shutCtx)
			return <-errCh
		case err := <-errCh:
			return err
		}
	default:
		return fmt.Errorf("unsupported MCP transport %q (expected stdio or http)", *transport)
	}
}
