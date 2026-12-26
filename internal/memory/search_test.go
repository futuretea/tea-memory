package memory

import (
	"testing"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestSearchPreservesCandidateOrderOnTies(t *testing.T) {
	ctx := t.Context()
	db := openTestDB(t)
	vec := []float32{1, 0}
	for _, content := range []string{"shared older", "shared first", "shared second"} {
		if _, err := db.CreateMemory(ctx, store.CreateInput{Content: content, ProjectID: "repo"}, vec); err != nil {
			t.Fatal(err)
		}
	}
	// Two rows share a timestamp; the oldest row was embedded first.
	if err := db.WriteTx(ctx, func(tx *store.Tx) error {
		_, err := tx.ExecContext(ctx, `UPDATE memories SET created_at = CASE content
			WHEN 'shared older' THEN '2026-01-01T00:00:00.000Z' ELSE '2026-01-02T00:00:00.000Z' END`)
		return err
	}); err != nil {
		t.Fatal(err)
	}

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return vec, nil },
	}
	for _, tc := range []struct {
		name string
		emb  Embedder
		want [2]string
	}{
		{"lexical", nil, [2]string{"shared first", "shared second"}},
		{"hybrid", emb, [2]string{"shared older", "shared first"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := NewService(db, nil, tc.emb)
			defer svc.Close()
			record := false
			sr, err := svc.Search(ctx, SearchRequest{Query: "shared", ProjectID: "repo", Limit: 2, RecordAccess: &record})
			if err != nil {
				t.Fatal(err)
			}
			if sr.ByWords != (tc.emb == nil) || len(sr.Results) != len(tc.want) {
				t.Fatalf("unexpected search path or result count: %+v", sr)
			}
			got := [2]string{sr.Results[0].Content, sr.Results[1].Content}
			if got != tc.want {
				t.Fatalf("tied results = %v, want %v", got, tc.want)
			}
		})
	}
}
