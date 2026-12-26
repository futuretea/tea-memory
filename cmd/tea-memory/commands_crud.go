package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net/url"
	"strings"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

type stringSliceFlag []string

func (s *stringSliceFlag) String() string { return strings.Join(*s, ",") }
func (s *stringSliceFlag) Set(v string) error {
	if t := strings.TrimSpace(v); t != "" {
		*s = append(*s, t)
	}
	return nil
}

func cmdAdd(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("add", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	durability := fs.String("durability", "permanent", "permanent or temporary")
	source := fs.String("source", "manual", "manual | auto | chat")
	projectID := fs.String("project", "", "Project scope ID")
	agentID := fs.String("agent", "", "Agent scope ID")
	userID := fs.String("user", "", "User namespace ID")
	threadID := fs.String("thread", "", "Source thread ID")
	var tags stringSliceFlag
	fs.Var(&tags, "tag", "Tag (repeatable)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	content := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if content == "" {
		return errors.New("usage: tea-memory add [flags] <content>")
	}
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	res, err := b.Create(ctx, store.CreateInput{
		Content: content,
		Metadata: store.MemoryMetadata{
			Source:     *source,
			Durability: *durability,
			Tags:       []string(tags),
		},
		ProjectID: *projectID,
		AgentID:   *agentID,
		UserID:    *userID,
		ThreadID:  *threadID,
	})
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, res)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Added %s (vector=%v)\n", res.Memory.ID, res.VectorStored)
	if res.Warning != "" {
		fmt.Fprintf(gf.stderr, "warning: %s\n", res.Warning)
	}
	return nil
}

func resolveRewriteFlag(rewrite, noRewrite bool) (*bool, error) {
	if rewrite && noRewrite {
		return nil, errors.New("--rewrite and --no-rewrite cannot be combined")
	}
	if rewrite {
		t := true
		return &t, nil
	}
	if noRewrite {
		f := false
		return &f, nil
	}
	return nil, nil
}

func cmdSearch(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	limit := fs.Int("limit", 10, "Maximum results")
	threshold := fs.Float64("threshold", cfg.Memory.SimilarityThreshold, "Minimum similarity score")
	projectID := fs.String("project", "", "Rank memories preferring this project")
	onlyProject := fs.String("only-project", "", "Filter strictly to this project")
	agentID := fs.String("agent", "", "Filter by agent ID")
	userID := fs.String("user", "", "Filter by user namespace")
	rewrite := fs.Bool("rewrite", false, "Enable LLM query rewriting for this search")
	noRewrite := fs.Bool("no-rewrite", false, "Disable LLM query rewriting for this search")
	var tags stringSliceFlag
	fs.Var(&tags, "tag", "Filter by tag (repeatable)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	query := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if query == "" {
		return errors.New("usage: tea-memory search [flags] <query>")
	}
	req := memory.SearchRequest{
		Query:       query,
		Limit:       *limit,
		Threshold:   *threshold,
		ProjectID:   *projectID,
		OnlyProject: *onlyProject,
		AgentID:     *agentID,
		Tags:        []string(tags),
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

	res, err := b.Search(ctx, req)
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
	if res.RewrittenQuery != "" {
		fmt.Fprintf(gf.stderr, "Rewritten query: %s\n", res.RewrittenQuery)
	}
	if len(res.Results) == 0 {
		fmt.Fprintln(gf.stdout, "No matching memories.")
		return nil
	}
	mode := "vector"
	if res.ByWords {
		mode = "words"
	}
	for i, m := range res.Results {
		badges := formatMemoryBadges(m.Memory, m.ProjectSame)
		fmt.Fprintf(gf.stdout, "%d. [%s %.3f] (%s) %s %s\n", i+1, mode, m.Score, m.ID, badges, m.Content)
	}
	return nil
}

func cmdList(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	limit := fs.Int("limit", 20, "Page size")
	offset := fs.Int("offset", 0, "Offset")
	projectID := fs.String("project", "", "Filter by project")
	agentID := fs.String("agent", "", "Filter by agent")
	userID := fs.String("user", "", "Filter by user")
	threadID := fs.String("thread", "", "Filter by thread")
	if err := fs.Parse(args); err != nil {
		return err
	}
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	items, total, err := b.List(ctx, store.ListFilter{
		Limit:     *limit,
		Offset:    *offset,
		ProjectID: *projectID,
		AgentID:   *agentID,
		UserID:    *userID,
		ThreadID:  *threadID,
	})
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{
			"items":  items,
			"total":  total,
			"limit":  *limit,
			"offset": *offset,
		})
		return nil
	}
	fmt.Fprintf(gf.stdout, "Memories (%d of %d):\n", len(items), total)
	for _, m := range items {
		fmt.Fprintf(gf.stdout, "- %s %s %s\n", m.ID, formatMemoryBadges(m, nil), m.Content)
	}
	return nil
}

func cmdGet(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	if len(args) != 1 {
		return errors.New("usage: tea-memory get <id>")
	}
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	m, err := b.Get(ctx, args[0])
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, m)
		return nil
	}
	fmt.Fprintf(gf.stdout, "ID: %s\nContent: %s\nSource: %s (%s)\nCreated: %s\n", m.ID, m.Content, m.Metadata.Source, m.Metadata.Durability, m.CreatedAt)
	return nil
}

func cmdUpdate(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	if len(args) < 2 {
		return errors.New("usage: tea-memory update <id> <new-content>")
	}
	id := args[0]
	content := strings.TrimSpace(strings.Join(args[1:], " "))
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	m, err := b.Update(ctx, id, store.UpdateInput{Content: &content})
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, m)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Updated %s\n", m.ID)
	return nil
}

func cmdDelete(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	if len(args) != 1 {
		return errors.New("usage: tea-memory delete <id>")
	}
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	if err := b.Delete(ctx, args[0]); err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"deleted": args[0]})
		return nil
	}
	fmt.Fprintf(gf.stdout, "Deleted %s\n", args[0])
	return nil
}

func cmdClear(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	fs := flag.NewFlagSet("clear", flag.ContinueOnError)
	fs.SetOutput(gf.stderr)
	yes := fs.Bool("yes", false, "Confirm destructive clear")
	projectID := fs.String("project", "", "Filter by project")
	agentID := fs.String("agent", "", "Filter by agent")
	userID := fs.String("user", "", "Filter by user")
	threadID := fs.String("thread", "", "Filter by thread")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if !*yes {
		return errors.New("refusing destructive clear without --yes")
	}
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	n, err := b.Clear(ctx, store.ListFilter{
		ProjectID: *projectID,
		AgentID:   *agentID,
		UserID:    *userID,
		ThreadID:  *threadID,
	})
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"deleted": n})
		return nil
	}
	fmt.Fprintf(gf.stdout, "Cleared %d memories\n", n)
	return nil
}

func formatMemoryBadges(m store.Memory, projectSame *bool) string {
	parts := []string{fmt.Sprintf("[%s/%s]", m.Metadata.Source, m.Metadata.Durability)}
	if m.ProjectID != "" {
		switch {
		case projectSame != nil && *projectSame:
			parts = append(parts, "[this project]")
		case projectSame != nil && !*projectSame:
			parts = append(parts, "[other project:"+m.ProjectID+"]")
		default:
			parts = append(parts, "[project:"+m.ProjectID+"]")
		}
	}
	if m.AgentID != "" {
		parts = append(parts, "[agent:"+m.AgentID+"]")
	}
	if len(m.Metadata.Tags) > 0 {
		tags := make([]string, 0, len(m.Metadata.Tags))
		for _, t := range m.Metadata.Tags {
			if t != "" {
				tags = append(tags, "#"+t)
			}
		}
		if len(tags) > 0 {
			parts = append(parts, "["+strings.Join(tags, ",")+"]")
		}
	}
	if len(m.CreatedAt) >= 10 {
		parts = append(parts, "("+m.CreatedAt[:10]+")")
	}
	return strings.Join(parts, " ")
}

func setIfNonEmpty(q url.Values, k, v string) {
	if v != "" {
		q.Set(k, v)
	}
}
