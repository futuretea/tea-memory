package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

// TestRetrievalEvalRealLocalModels runs the shared Chinese/English + code
// retrieval benchmark against real local ONNX models when TEA_MEMORY_EVAL_MODELS_DIR
// is explicitly supplied (skipped in normal offline `go test ./...`).
func TestRetrievalEvalRealLocalModels(t *testing.T) {
	modelsDir := strings.TrimSpace(os.Getenv("TEA_MEMORY_EVAL_MODELS_DIR"))
	if modelsDir == "" {
		t.Skip("set TEA_MEMORY_EVAL_MODELS_DIR to run real local ONNX retrieval evaluation")
	}
	raw, err := os.ReadFile(filepath.Join("..", "..", "internal", "memory", "testdata", "retrieval_eval.json"))
	if err != nil {
		t.Fatalf("read shared eval corpus: %v", err)
	}
	var corpus struct {
		Memories []struct {
			Key       string   `json:"key"`
			ProjectID string   `json:"projectId"`
			Tags      []string `json:"tags"`
			Content   string   `json:"content"`
		} `json:"memories"`
		Queries []struct {
			ID        string   `json:"id"`
			Category  string   `json:"category"`
			Query     string   `json:"query"`
			ProjectID string   `json:"projectId"`
			Expected  []string `json:"expected"`
		} `json:"queries"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatal(err)
	}

	modelList := strings.TrimSpace(os.Getenv("TEA_MEMORY_EVAL_MODELS"))
	var models []string
	if modelList != "" {
		for _, m := range strings.Split(modelList, ",") {
			if s := strings.TrimSpace(m); s != "" {
				models = append(models, s)
			}
		}
	} else {
		models = []string{"all-MiniLM-L6-v2", "multilingual-e5-small"}
	}

	ctx := context.Background()
	for _, modelID := range models {
		t.Run(modelID, func(t *testing.T) {
			info, ok := localembed.Resolve(modelID)
			if !ok {
				t.Fatalf("unknown local model %q", modelID)
			}
			runner := localembed.NewRunner(modelsDir)
			defer runner.Close()
			if !localembed.IsDownloaded(modelsDir, info) {
				if os.Getenv("TEA_MEMORY_EVAL_DOWNLOAD") == "1" {
					if err := runner.Download(ctx, info.ID); err != nil {
						t.Fatalf("download %s: %v", info.ID, err)
					}
				} else {
					t.Skipf("model %s not present under %s (set TEA_MEMORY_EVAL_DOWNLOAD=1 to fetch into eval dir)", info.ID, modelsDir)
				}
			}

			dir := t.TempDir()
			cfg := config.Default(dir)
			cfg.Memory.EmbeddingModel = "local:" + info.ID
			cfg.Memory.QueryRewriting = false
			db, err := store.Open(cfg.DBPath())
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()

			emb := &embeddings.Client{Cfg: func() *config.Config { return cfg }, Local: runner}
			svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
			defer svc.Close()

			idToKey := make(map[string]string, len(corpus.Memories))
			for _, m := range corpus.Memories {
				res, err := svc.Create(ctx, store.CreateInput{
					Content:   m.Content,
					ProjectID: m.ProjectID,
					Metadata:  store.MemoryMetadata{Tags: m.Tags, Source: "manual", Durability: "permanent"},
				})
				if err != nil || !res.VectorStored {
					t.Fatalf("seed %s failed: vector=%v err=%v", m.Key, res != nil && res.VectorStored, err)
				}
				idToKey[res.Memory.ID] = m.Key
			}

			type bucket struct {
				total, hit1, hit3, hit5 int
				mrr5                    float64
			}
			overall := bucket{}
			byCat := map[string]*bucket{}
			rec := false
			rew := false
			for _, q := range corpus.Queries {
				sr, err := svc.Search(ctx, memory.SearchRequest{
					Query:        q.Query,
					ProjectID:    q.ProjectID,
					Limit:        5,
					Threshold:    0.1,
					RecordAccess: &rec,
					RewriteQuery: &rew,
				})
				if err != nil || sr == nil || sr.ByWords {
					warn := ""
					byWords := false
					if sr != nil {
						warn = sr.Warning
						byWords = sr.ByWords
					}
					t.Fatalf("query %s failed or fell back to words (byWords=%v warn=%q err=%v)", q.ID, byWords, warn, err)
				}
				rank := 0
				got := make([]string, 0, len(sr.Results))
				for i, r := range sr.Results {
					k := idToKey[r.ID]
					got = append(got, k)
					if rank == 0 && slices.Contains(q.Expected, k) {
						rank = i + 1
					}
				}
				b := byCat[q.Category]
				if b == nil {
					b = &bucket{}
					byCat[q.Category] = b
				}
				for _, tgt := range []*bucket{&overall, b} {
					tgt.total++
					if rank == 1 {
						tgt.hit1++
					}
					if rank > 0 && rank <= 3 {
						tgt.hit3++
					}
					if rank > 0 && rank <= 5 {
						tgt.hit5++
						tgt.mrr5 += 1.0 / float64(rank)
					}
				}
				if rank != 1 {
					t.Logf("[%s miss@1] %s (%s) rank=%d query=%q want=%v got=%v", info.ID, q.ID, q.Category, rank, q.Query, q.Expected, got)
				}
			}
			t.Logf("%s OVERALL (n=%d): R@1=%.3f (%d/%d) R@3=%.3f (%d/%d) R@5=%.3f (%d/%d) MRR@5=%.3f",
				info.ID, overall.total,
				float64(overall.hit1)/float64(overall.total), overall.hit1, overall.total,
				float64(overall.hit3)/float64(overall.total), overall.hit3, overall.total,
				float64(overall.hit5)/float64(overall.total), overall.hit5, overall.total,
				overall.mrr5/float64(overall.total),
			)
			for _, cat := range []string{"en-semantic", "zh-semantic", "zh-en-mixed", "code-ident", "project-scope"} {
				if b := byCat[cat]; b != nil {
					t.Logf("  %-14s (n=%d): R@1=%.3f R@3=%.3f R@5=%.3f MRR@5=%.3f",
						cat, b.total,
						float64(b.hit1)/float64(b.total),
						float64(b.hit3)/float64(b.total),
						float64(b.hit5)/float64(b.total),
						b.mrr5/float64(b.total),
					)
				}
			}
		})
	}
}
