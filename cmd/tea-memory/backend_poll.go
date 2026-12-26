package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

// RunRebuild starts an async rebuild (202 Accepted) and polls /api/memories/rebuild-progress
// directly on the bound daemon client without ever respawning a stopped daemon.
func (b *daemonBackend) RunRebuild(ctx context.Context, progress io.Writer) error {
	var start struct {
		JobID   string                 `json:"jobId"`
		Status  string                 `json:"status"`
		Rebuild memory.RebuildProgress `json:"rebuild"`
	}
	pollCl, err := b.doJSON(ctx, shortJobStartTimeout, http.MethodPost, "/api/memories/rebuild", nil, &start)
	if err != nil {
		return err
	}
	jobID := start.JobID
	if jobID == "" {
		jobID = start.Rebuild.JobID
	}
	if jobID == "" {
		return errors.New("daemon rebuild response missing jobId")
	}
	if progress != nil {
		fmt.Fprintf(progress, "Started embedding rebuild (%s)...\n", jobID)
	}
	lastCurrent := -1
	for {
		var prog memory.RebuildProgress
		if err := pollCl.DoJSONWithTimeout(ctx, pollRequestTimeout, http.MethodGet, "/api/memories/rebuild-progress", nil, &prog); err != nil {
			if ctx.Err() != nil {
				return fmt.Errorf("disconnected while rebuild %s is still running in daemon (check `tea-memory status`)", jobID)
			}
			return fmt.Errorf("daemon stopped or restarted while rebuild %s was running: %w", jobID, err)
		}
		if prog.Status == "idle" && prog.JobID == "" {
			return fmt.Errorf("daemon restarted while rebuild %s was running", jobID)
		}
		if prog.JobID != "" && prog.JobID != jobID {
			return fmt.Errorf("rebuild %s was superseded by job %s (status=%s)", jobID, prog.JobID, prog.Status)
		}
		switch prog.Status {
		case "completed":
			return nil
		case "cancelled":
			return errors.New("rebuild cancelled")
		case "error":
			if prog.Error != "" {
				return errors.New(prog.Error)
			}
			return errors.New("embedding rebuild failed")
		case "rebuilding":
			if progress != nil && prog.Total > 0 && prog.Current != lastCurrent {
				fmt.Fprintf(progress, "Rebuilding embeddings: %d/%d\n", prog.Current, prog.Total)
				lastCurrent = prog.Current
			}
		}
		if err := waitPoll(ctx, b.interval()); err != nil {
			return fmt.Errorf("disconnected while rebuild %s is still running in daemon (check `tea-memory status`)", jobID)
		}
	}
}

// RunSleep starts an async sleep run (202 Accepted) and polls /api/memories/sleep/status
// (falling back to /api/memories/sleep/runs) directly on the bound daemon client without
// respawning a stopped daemon.
func (b *daemonBackend) RunSleep(ctx context.Context, progress io.Writer) (*store.SleepRun, error) {
	var start struct {
		RunID  string         `json:"runId"`
		Status string         `json:"status"`
		Run    store.SleepRun `json:"run"`
	}
	pollCl, err := b.doJSON(ctx, shortJobStartTimeout, http.MethodPost, "/api/memories/sleep/run", nil, &start)
	if err != nil {
		return nil, err
	}
	runID := start.RunID
	if runID == "" {
		runID = start.Run.ID
	}
	if runID == "" {
		return nil, errors.New("daemon sleep run response missing runId")
	}
	if progress != nil {
		fmt.Fprintf(progress, "Started sleep consolidation (%s)...\n", runID)
	}
	stuckChecks := 0
	for {
		var st memory.SleepStatus
		if err := pollCl.DoJSONWithTimeout(ctx, pollRequestTimeout, http.MethodGet, "/api/memories/sleep/status", nil, &st); err != nil {
			if ctx.Err() != nil {
				return nil, fmt.Errorf("disconnected while sleep run %s is still running in daemon (check `tea-memory sleep status` or cancel via `tea-memory sleep cancel`)", runID)
			}
			return nil, fmt.Errorf("daemon stopped or restarted while sleep run %s was running: %w", runID, err)
		}
		if st.Sleeping && st.CurrentRunID == runID {
			stuckChecks = 0
			if err := waitPoll(ctx, b.interval()); err != nil {
				return nil, fmt.Errorf("disconnected while sleep run %s is still running in daemon (check `tea-memory sleep status` or cancel via `tea-memory sleep cancel`)", runID)
			}
			continue
		}
		found, err := findSleepRunOnClient(ctx, pollCl, runID, st.LastRun)
		if err != nil {
			if ctx.Err() != nil {
				return nil, fmt.Errorf("disconnected while sleep run %s is still running in daemon (check `tea-memory sleep status`)", runID)
			}
			return nil, fmt.Errorf("daemon stopped or restarted while sleep run %s was running: %w", runID, err)
		}
		if found != nil && found.Status != "running" {
			return found, nil
		}
		stuckChecks++
		if stuckChecks >= 2 {
			return nil, fmt.Errorf("sleep run %s is no longer active in daemon without reaching a terminal status (daemon may have failed persisting status or restarted)", runID)
		}
		if err := waitPoll(ctx, b.interval()); err != nil {
			return nil, fmt.Errorf("disconnected while sleep run %s is still running in daemon (check `tea-memory sleep status`)", runID)
		}
	}
}

func findSleepRunOnClient(ctx context.Context, cl *daemon.Client, runID string, last *store.SleepRun) (*store.SleepRun, error) {
	if last != nil && last.ID == runID {
		r := *last
		return &r, nil
	}
	var wrap struct {
		Runs []store.SleepRun `json:"runs"`
	}
	if err := cl.DoJSONWithTimeout(ctx, pollRequestTimeout, http.MethodGet, "/api/memories/sleep/runs?limit=20", nil, &wrap); err != nil {
		return nil, err
	}
	for i := range wrap.Runs {
		if wrap.Runs[i].ID == runID {
			r := wrap.Runs[i]
			return &r, nil
		}
	}
	return nil, nil
}

func waitPoll(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
