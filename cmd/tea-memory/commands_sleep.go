package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
)

func cmdSleep(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	sub := "status"
	rest := []string{}
	if len(args) > 0 {
		sub = args[0]
		rest = args[1:]
	}
	switch sub {
	case "status":
		return cmdSleepStatus(ctx, gf, cfg)
	case "run":
		return cmdSleepRun(ctx, gf, cfg)
	case "preview":
		return cmdSleepPreview(ctx, gf, cfg)
	case "cancel":
		return cmdSleepCancel(ctx, gf, cfg)
	case "runs":
		return cmdSleepRuns(ctx, gf, cfg, rest)
	default:
		return fmt.Errorf("unknown sleep subcommand %q (expected status|run|preview|cancel|runs)", sub)
	}
}

func cmdSleepStatus(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	st, err := b.SleepStatus(ctx)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, st)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Sleeping: %v | Next run: %s | Archive: %d | Enabled: %v (%s)\n",
		st.Sleeping, st.NextRunDate, st.ArchiveCount, st.Settings.Enabled, st.Settings.DailyTime)
	return nil
}

func cmdSleepRun(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	var prog io.Writer
	if !gf.asJSON {
		prog = gf.stderr
	}
	run, err := b.RunSleep(ctx, prog)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, run)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Sleep run %s [%s]: examined=%d exact=%d expired=%d sim=%d llm=%d tokens=%d/%d\n",
		run.ID, run.Status, run.Examined, run.ArchivedExact, run.ArchivedExpired,
		run.ArchivedSimilarity, run.ArchivedLLM, run.InputTokens, run.OutputTokens)
	return nil
}

func cmdSleepPreview(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	report, err := b.PreviewSleepCycle(ctx)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, report)
		return nil
	}
	if report.Skipped != "" {
		fmt.Fprintf(gf.stdout, "Preview skipped: %s\n", report.Skipped)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Preview: examined=%d archiveProposed=%d synthesisProposed=%d tokens=%d/%d\n",
		report.Examined, len(report.ArchiveProposed), len(report.SynthesisProposed),
		report.InputTokens, report.OutputTokens)
	if len(report.ArchiveProposed) > 0 {
		fmt.Fprintf(gf.stdout, "Archive proposals (%d):\n", len(report.ArchiveProposed))
		for _, p := range report.ArchiveProposed {
			reason := p.Reason
			if p.MergedInto != "" {
				reason += " -> " + p.MergedInto
			}
			fmt.Fprintf(gf.stdout, "- (%s) [%s] %s\n", p.ID, reason, singleLineText(p.Content))
		}
	}
	if len(report.SynthesisProposed) > 0 {
		fmt.Fprintf(gf.stdout, "Synthesis proposals (%d):\n", len(report.SynthesisProposed))
		for _, s := range report.SynthesisProposed {
			dur := s.Durability
			if dur == "" {
				dur = "permanent"
			}
			src := strings.Join(s.SourceIDs, ",")
			if src != "" {
				fmt.Fprintf(gf.stdout, "- [%s] (from %s) %s\n", dur, src, singleLineText(s.Content))
			} else {
				fmt.Fprintf(gf.stdout, "- [%s] %s\n", dur, singleLineText(s.Content))
			}
		}
	}
	return nil
}

func singleLineText(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(strings.TrimSpace(s), "\r\n", " "), "\n", " ")
}

func cmdSleepCancel(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	if gf.direct {
		return errors.New("sleep cancel requires a running daemon (omit --direct)")
	}
	cl := daemon.RunningClient(ctx, cfg)
	if cl == nil {
		if gf.asJSON {
			writeJSONOut(gf.stdout, map[string]any{"success": false, "message": "no running daemon"})
			return nil
		}
		fmt.Fprintln(gf.stdout, "No running tea-memory daemon.")
		return nil
	}
	if err := cl.DoJSON(ctx, http.MethodPost, "/api/memories/sleep/cancel", nil, nil); err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"success": true})
		return nil
	}
	fmt.Fprintln(gf.stdout, "Sleep cancellation requested.")
	return nil
}

func cmdSleepRuns(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("sleep runs", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	limit := fs.Int("limit", 20, "Maximum runs to show")
	if err := fs.Parse(args); err != nil {
		return err
	}
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	runs, err := b.ListSleepRuns(ctx, *limit)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"runs": runs})
		return nil
	}
	if len(runs) == 0 {
		fmt.Fprintln(gf.stdout, "No sleep runs recorded.")
		return nil
	}
	for _, r := range runs {
		fmt.Fprintf(gf.stdout, "- %s [%s/%s] %s examined=%d exact=%d expired=%d sim=%d llm=%d\n",
			r.ID, r.Status, r.Trigger, r.StartedAt, r.Examined, r.ArchivedExact, r.ArchivedExpired, r.ArchivedSimilarity, r.ArchivedLLM)
	}
	return nil
}
