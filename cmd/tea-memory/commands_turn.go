package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/memory"
)

func cmdRetrieve(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("retrieve", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	limit := fs.Int("limit", cfg.Memory.MaxRetrievedMemories, "Maximum memories to retrieve")
	threshold := fs.Float64("threshold", cfg.Memory.SimilarityThreshold, "Minimum similarity score")
	projectID := fs.String("project", "", "Rank memories preferring this project")
	onlyProject := fs.String("only-project", "", "Filter strictly to this project")
	agentID := fs.String("agent", "", "Filter by agent ID")
	userID := fs.String("user", "", "Filter by user namespace")
	threadID := fs.String("thread", "", "Filter by thread ID")
	rewrite := fs.Bool("rewrite", false, "Enable LLM query rewriting")
	noRewrite := fs.Bool("no-rewrite", false, "Disable LLM query rewriting")
	auto := fs.Bool("auto", false, "Honor memory.enabled and memory.autoRetrieve config flags")
	if err := fs.Parse(args); err != nil {
		return err
	}
	message := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if message == "" {
		return errors.New("usage: tea-memory retrieve [flags] <message>")
	}
	req := memory.RetrieveRequest{
		Message:     message,
		Limit:       *limit,
		Threshold:   threshold,
		ProjectID:   *projectID,
		OnlyProject: *onlyProject,
		AgentID:     *agentID,
		ThreadID:    *threadID,
		Auto:        *auto,
	}
	if *userID != "" {
		req.UserIDs = []string{*userID}
	}
	rw, err := resolveRewriteFlag(*rewrite, *noRewrite)
	if err != nil {
		return err
	}
	req.RewriteQuery = rw

	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	res, err := b.Retrieve(ctx, req)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, res)
		return nil
	}
	if res.Warning != "" {
		fmt.Fprintf(gf.stderr, "warning: %s\n", res.Warning)
	}
	if res.Skipped != "" {
		fmt.Fprintf(gf.stdout, "Skipped: %s\n", res.Skipped)
		return nil
	}
	if res.Context == "" {
		fmt.Fprintln(gf.stdout, "No relevant memories.")
		return nil
	}
	fmt.Fprintln(gf.stdout, res.Context)
	return nil
}

func cmdExtract(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("extract", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	filePath := fs.String("file", "", "JSON file of TurnMessage array (or '-' for stdin)")
	userMsg := fs.String("user-msg", "", "Single user message (paired with --assistant-msg)")
	assistantMsg := fs.String("assistant-msg", "", "Single assistant message (paired with --user-msg)")
	projectID := fs.String("project", "", "Project scope ID")
	agentID := fs.String("agent", "", "Agent scope ID")
	userID := fs.String("user", "", "User namespace ID")
	threadID := fs.String("thread", "", "Thread ID")
	messageID := fs.String("message-id", "", "Source message ID")
	tz := fs.String("tz", "", "IANA timezone for temporary cleanup clock")
	auto := fs.Bool("auto", false, "Honor memory.enabled and memory.autoSummarize config flags")
	if err := fs.Parse(args); err != nil {
		return err
	}

	var msgs []memory.TurnMessage
	switch {
	case *filePath != "":
		var raw []byte
		var err error
		if *filePath == "-" {
			raw, err = io.ReadAll(io.LimitReader(os.Stdin, 4<<20))
		} else {
			raw, err = os.ReadFile(*filePath)
		}
		if err != nil {
			return err
		}
		if err := json.Unmarshal(raw, &msgs); err != nil {
			return fmt.Errorf("parse messages JSON: %w", err)
		}
	case strings.TrimSpace(*userMsg) != "" && strings.TrimSpace(*assistantMsg) != "":
		nowISO := time.Now().UTC().Format("2006-01-02T15:04:05.000Z")
		msgs = []memory.TurnMessage{
			{Role: "user", ID: *messageID, Content: *userMsg, SentAt: nowISO, TimeZone: *tz},
			{Role: "assistant", Content: *assistantMsg, SentAt: nowISO, TimeZone: *tz},
		}
	default:
		return errors.New("usage: tea-memory extract --file <messages.json|-> OR --user-msg <text> --assistant-msg <text>")
	}

	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	res, err := b.Extract(ctx, memory.ExtractRequest{
		Messages:  msgs,
		ThreadID:  *threadID,
		MessageID: *messageID,
		UserID:    *userID,
		AgentID:   *agentID,
		ProjectID: *projectID,
		TimeZone:  *tz,
		Auto:      *auto,
	})
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, res)
		return nil
	}
	if res.Skipped != "" {
		fmt.Fprintf(gf.stdout, "Skipped: %s\n", res.Skipped)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Extracted: %d created, %d deleted (model=%s)\n", len(res.Created), len(res.Deleted), res.UsedModel)
	return nil
}
