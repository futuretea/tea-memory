package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
)

func cmdDaemon(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	sub := "status"
	if len(args) > 0 {
		sub = args[0]
	}
	switch sub {
	case "status":
		return cmdDaemonStatus(ctx, gf, cfg)
	case "stop":
		return cmdDaemonStop(ctx, gf, cfg)
	case "restart":
		return cmdDaemonRestart(ctx, gf, cfg)
	default:
		return fmt.Errorf("unknown daemon subcommand %q (expected status|stop|restart)", sub)
	}
}

func cmdDaemonStatus(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	cl := daemon.RunningClient(ctx, cfg)
	meta, metaErr := daemon.ReadMeta(cfg.DaemonMetaPath())
	metaExists := metaErr == nil
	if !metaExists {
		_, statErr := os.Stat(cfg.DaemonMetaPath())
		metaExists = statErr == nil
	}
	lockHeld, _ := daemon.IsLockHeld(cfg.DaemonLockPath())

	state := "stopped"
	pid := 0
	addr := ""
	daemonVersion := ""
	startedAt := ""
	if cl != nil {
		state = "running"
		if meta != nil {
			pid = meta.PID
			addr = meta.Addr
			daemonVersion = meta.Version
			startedAt = meta.StartedAt
		}
	} else if lockHeld {
		state = "stopping"
	}
	staleMeta := cl == nil && !lockHeld && metaExists

	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{
			"running":   cl != nil,
			"state":     state,
			"pid":       pid,
			"addr":      addr,
			"version":   daemonVersion,
			"startedAt": startedAt,
			"lockHeld":  lockHeld,
			"staleMeta": staleMeta,
		})
		return nil
	}
	switch state {
	case "running":
		if daemonVersion != "" {
			fmt.Fprintf(gf.stdout, "Daemon running on http://%s (pid=%d, version=%s, started=%s)\n", addr, pid, daemonVersion, startedAt)
		} else {
			fmt.Fprintf(gf.stdout, "Daemon running on http://%s (pid=%d, started=%s)\n", addr, pid, startedAt)
		}
	case "stopping":
		fmt.Fprintln(gf.stdout, "Daemon is stopping or starting (lock held).")
	default:
		if staleMeta {
			fmt.Fprintf(gf.stdout, "Daemon stopped (stale metadata found at %s).\n", cfg.DaemonMetaPath())
		} else {
			fmt.Fprintln(gf.stdout, "Daemon stopped.")
		}
	}
	return nil
}

var ensureClientFn = ensureClient

func stopDaemonIfRunning(ctx context.Context, cfg *config.Config) (bool, error) {
	cl := daemon.RunningClient(ctx, cfg)
	if cl != nil {
		// Ignore transient connection-reset/EOF when the server closes right after accepting shutdown;
		// lock release below proves clean termination.
		if err := cl.DoJSONWithTimeout(ctx, 5*time.Second, http.MethodPost, "/api/shutdown", nil, nil); err != nil {
			if ctx.Err() != nil {
				return false, ctx.Err()
			}
			var herr *daemon.HTTPStatusError
			if errors.As(err, &herr) {
				return false, err
			}
		}
	}
	lockHeld, err := daemon.IsLockHeld(cfg.DaemonLockPath())
	if err != nil {
		return false, err
	}
	if cl == nil && !lockHeld {
		return false, nil
	}
	if err := daemon.WaitLockReleased(ctx, cfg.DaemonLockPath(), daemon.DefaultLockWaitTimeout); err != nil {
		return false, err
	}
	return true, nil
}

func cmdDaemonStop(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	stopped, err := stopDaemonIfRunning(ctx, cfg)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"stopped": stopped, "running": false})
		return nil
	}
	if !stopped {
		fmt.Fprintln(gf.stdout, "No running tea-memory daemon.")
		return nil
	}
	fmt.Fprintln(gf.stdout, "Stopped tea-memory daemon.")
	return nil
}

func cmdDaemonRestart(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	wasRunning, err := stopDaemonIfRunning(ctx, cfg)
	if err != nil {
		return err
	}
	if _, err := ensureClientFn(ctx, cfg); err != nil {
		return err
	}
	meta, _ := daemon.ReadMeta(cfg.DaemonMetaPath())
	pid, addr, daemonVersion := 0, cfg.ListenAddr, ""
	if meta != nil {
		pid, addr, daemonVersion = meta.PID, meta.Addr, meta.Version
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{
			"restarted":  true,
			"wasRunning": wasRunning,
			"running":    true,
			"pid":        pid,
			"addr":       addr,
			"version":    daemonVersion,
		})
		return nil
	}
	if daemonVersion != "" {
		fmt.Fprintf(gf.stdout, "Restarted tea-memory daemon on http://%s (pid=%d, version=%s)\n", addr, pid, daemonVersion)
	} else {
		fmt.Fprintf(gf.stdout, "Restarted tea-memory daemon on http://%s (pid=%d)\n", addr, pid)
	}
	return nil
}
