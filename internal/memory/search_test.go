package memory

import (
	"cmp"
	"slices"
	"strconv"
	"strings"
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

func TestTopHitsMatchesStableSort(t *testing.T) {
	// Repeatedly raise the cutoff, then tie it across batches.
	var all []scoredID
	for i := range 3*wordsLook + 7 {
		all = append(all, scoredID{id: strconv.Itoa(i), score: float64(i / 4 % 211)})
	}
	want := slices.Clone(all)
	slices.SortStableFunc(want, func(a, b scoredID) int { return cmp.Compare(b.score, a.score) })
	for _, limit := range []int{1, 5, wordsLook, len(all), len(all) + 1} {
		hits := topHits{limit: limit}
		for _, h := range all {
			hits.add(h.id, h.score)
		}
		if got := hits.trim(); !slices.Equal(got, want[:min(limit, len(want))]) {
			t.Errorf("limit %d: top hits differ from stable full ranking", limit)
		}
	}
}

func TestHybridRescuePreservesLexicalOrder(t *testing.T) {
	snap := &embedSnapshot{
		dim: 2, ids: []string{"zero", "negative", "unrelated"},
		vecs: []float32{0, 0, -1, 0, 0, 1},
	}
	lex := []scoredID{{"pending", 1}, {"zero", 1}, {"negative", 1}, {"weak", 0.5}}
	// A valid vector wins ties before lexical-only hits, even with negative cosine.
	got := scoreSnapshotHybrid(snap, []float32{1, 0}, lex, hybridLexWeight, hybridLexWeight, 5)
	want := []scoredID{{"negative", hybridLexWeight}, {"pending", hybridLexWeight}, {"zero", hybridLexWeight}}
	if !slices.Equal(got, want) {
		t.Fatalf("hybrid hits = %v, want %v", got, want)
	}
}

func TestDimensionMismatchDoesNotBuildOnFirstSearch(t *testing.T) {
	ctx := t.Context()
	db := openTestDB(t)
	svc := NewService(db, nil, nil)
	defer svc.Close()
	if _, err := db.CreateMemory(ctx, store.CreateInput{Content: "quartz"}, []float32{1, 0, 0}); err != nil {
		t.Fatal(err)
	}
	req := SearchRequest{Query: "quartz"}
	for i := range 2 {
		hits := svc.lexicalHits(ctx, req.Query, 1)
		sr, err := svc.searchWithVectors(ctx, req.Query, "", []float32{1, 0}, hits, req, 0, 5)
		if err != nil || !sr.ByWords || len(sr.Results) != 1 {
			t.Fatalf("lexical fallback: %+v, err=%v", sr, err)
		}
		if (svc.words.postings != nil) != (i > 0) {
			t.Fatalf("unexpected index state on search %d", i)
		}
	}
}

func TestDimensionMismatchRefreshesLexicalHits(t *testing.T) {
	ctx := t.Context()
	db := openTestDB(t)
	svc := NewService(db, nil, nil)
	defer svc.Close()
	m, err := db.CreateMemory(ctx, store.CreateInput{Content: "quartz"}, []float32{1, 0})
	if err != nil {
		t.Fatal(err)
	}
	req := SearchRequest{Query: "quartz"}
	// Exercise the mismatch path with an already indexed corpus.
	svc.lexicalHits(ctx, req.Query, 1)
	hits := svc.lexicalHits(ctx, req.Query, 1)
	if len(hits) != 1 || hits[0].id != m.ID {
		t.Fatalf("expected original lexical match, got %v", hits)
	}
	// Simulate a write between lexical ranking and the vector snapshot read.
	content := "banana"
	if _, err := db.UpdateMemory(ctx, m.ID, store.UpdateInput{Content: &content}, []float32{1, 0, 0}, false); err != nil {
		t.Fatal(err)
	}
	sr, err := svc.searchWithVectors(ctx, req.Query, "", []float32{1, 0}, hits, req, 0, 5)
	if err != nil {
		t.Fatal(err)
	}
	if !sr.ByWords || !strings.Contains(sr.Warning, "dimension mismatch") || len(sr.Results) != 0 {
		t.Fatalf("expected fresh lexical fallback, got %+v", sr)
	}
	got, err := db.GetMemory(ctx, m.ID)
	if err != nil || got.Metadata.AccessCount != 0 {
		t.Fatalf("stale match recorded as accessed: %+v, err=%v", got, err)
	}
}
