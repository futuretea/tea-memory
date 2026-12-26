package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/localembed"
)

func cmdStats(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	st, err := b.Stats(ctx)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, st)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Total: %d (with vectors: %d, without: %d, archive: %d)\n",
		st.Total, st.WithVectors, st.WithoutVectors, st.ArchiveTotal)
	return nil
}

func cmdStatus(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	st, err := b.Status(ctx)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, st)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Ready: %v | Active model: %s | Stored model: %s | Needs rebuild: %v\n",
		st.Ready, st.ActiveEmbeddingModel, st.StoredEmbeddingModel, st.NeedsRebuild)
	if eh := st.ExtractHealth; eh != nil && eh.ConsecutiveErrors > 0 {
		modelPart := ""
		if eh.Model != "" {
			modelPart = " on " + eh.Model
		}
		fmt.Fprintf(gf.stdout, "Extract warning: %d consecutive failure(s)%s (%s)\n",
			eh.ConsecutiveErrors, modelPart, eh.LastError)
	}
	return nil
}

func cmdRebuild(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	var prog io.Writer
	if !gf.asJSON {
		prog = gf.stderr
	}
	if err := b.RunRebuild(ctx, prog); err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"success": true})
		return nil
	}
	fmt.Fprintln(gf.stdout, "Embedding rebuild completed.")
	return nil
}

func cmdArchive(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	if len(args) == 0 {
		return errors.New("usage: tea-memory archive <list|restore> [args...]")
	}
	switch args[0] {
	case "list":
		return cmdArchiveList(ctx, gf, cfg)
	case "restore":
		if len(args) != 2 {
			return errors.New("usage: tea-memory archive restore <archive-id>")
		}
		return cmdArchiveRestore(ctx, gf, cfg, args[1])
	default:
		return fmt.Errorf("unknown archive subcommand %q", args[0])
	}
}

func cmdArchiveList(ctx context.Context, gf *appFlags, cfg *config.Config) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	items, total, err := b.ListArchive(ctx, "", 50, 0)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, map[string]any{"items": items, "total": total})
		return nil
	}
	fmt.Fprintf(gf.stdout, "Archive (%d of %d):\n", len(items), total)
	for _, e := range items {
		fmt.Fprintf(gf.stdout, "- %s [%s] %s\n", e.ID, e.ArchivedReason, e.Content)
	}
	return nil
}

func cmdArchiveRestore(ctx context.Context, gf *appFlags, cfg *config.Config, archiveID string) error {
	b, err := openBackend(ctx, gf, cfg)
	if err != nil {
		return err
	}
	defer b.Close()

	res, err := b.RestoreArchive(ctx, archiveID)
	if err != nil {
		return err
	}
	if gf.asJSON {
		writeJSONOut(gf.stdout, res)
		return nil
	}
	fmt.Fprintf(gf.stdout, "Restored as %s (vector=%v)\n", res.Memory.ID, res.VectorStored)
	return nil
}

func cmdModels(ctx context.Context, gf *appFlags, cfg *config.Config, args []string) error {
	sub := "list"
	if len(args) > 0 {
		sub = args[0]
	}
	runner := localembed.NewRunner(cfg.ModelsDir())
	defer runner.Close()

	switch sub {
	case "list":
		models := runner.ListModels()
		if gf.asJSON {
			writeJSONOut(gf.stdout, map[string]any{"models": models})
			return nil
		}
		for _, m := range models {
			mark := "not-downloaded"
			if m.Downloaded {
				mark = "downloaded"
			}
			fmt.Fprintf(gf.stdout, "- %s (%d dims, %s) [%s] — %s\n", m.ID, m.Dimensions, m.SizeLabel, mark, m.Description)
		}
		return nil
	case "download":
		if len(args) != 2 {
			return errors.New("usage: tea-memory models download <model-id>")
		}
		if err := runner.Download(ctx, args[1]); err != nil {
			return err
		}
		if gf.asJSON {
			writeJSONOut(gf.stdout, map[string]any{"success": true, "modelId": args[1]})
			return nil
		}
		fmt.Fprintf(gf.stdout, "Downloaded %s\n", args[1])
		return nil
	case "delete":
		if len(args) != 2 {
			return errors.New("usage: tea-memory models delete <model-id>")
		}
		// Route delete through a running daemon first so its resident mmap cache is released.
		if !gf.direct {
			if cl := daemon.RunningClient(ctx, cfg); cl != nil {
				if err := cl.DoJSON(ctx, http.MethodDelete, "/api/local-embeddings/models/"+url.PathEscape(args[1]), nil, nil); err != nil {
					return err
				}
				if gf.asJSON {
					writeJSONOut(gf.stdout, map[string]any{"success": true, "modelId": args[1]})
					return nil
				}
				fmt.Fprintf(gf.stdout, "Deleted local model %s\n", args[1])
				return nil
			}
		}
		if err := runner.DeleteModel(args[1]); err != nil {
			return err
		}
		if gf.asJSON {
			writeJSONOut(gf.stdout, map[string]any{"success": true, "modelId": args[1]})
			return nil
		}
		fmt.Fprintf(gf.stdout, "Deleted local model %s\n", args[1])
		return nil
	default:
		return fmt.Errorf("unknown models subcommand %q", sub)
	}
}

func cmdConfig(gf *appFlags, cfg *config.Config, args []string) error {
	sub := "show"
	if len(args) > 0 {
		sub = args[0]
	}
	switch sub {
	case "show":
		writeJSONOut(gf.stdout, cfg.SanitizedMap())
		return nil
	case "set":
		if len(args) != 3 {
			return errors.New("usage: tea-memory config set <key> <value>")
		}
		// Load file-only config so transient process env overrides are never persisted.
		fileCfg, err := config.LoadFile(cfg.DataDir)
		if err != nil {
			return err
		}
		key, val := args[1], args[2]
		switch key {
		case "listenAddr":
			if err := config.ValidateLoopbackAddr(val); err != nil {
				return err
			}
			fileCfg.ListenAddr = val
		case "reuseTeaAuth":
			fileCfg.ReuseTeaAuth = val == "true" || val == "1"
		case "memory.embeddingModel":
			fileCfg.Memory.EmbeddingModel = val
		case "memory.llmModel":
			fileCfg.Memory.LLMModel = val
		case "memory.enabled":
			fileCfg.Memory.Enabled = val == "true" || val == "1"
		case "memory.queryRewriting":
			fileCfg.Memory.QueryRewriting = val == "true" || val == "1"
		default:
			return fmt.Errorf("unsupported config key %q", key)
		}
		if err := config.Save(fileCfg); err != nil {
			return err
		}
		if gf.asJSON {
			writeJSONOut(gf.stdout, fileCfg.SanitizedMap())
			return nil
		}
		fmt.Fprintf(gf.stdout, "Saved %s = %s\n", key, val)
		return nil
	default:
		return fmt.Errorf("unknown config subcommand %q", sub)
	}
}
