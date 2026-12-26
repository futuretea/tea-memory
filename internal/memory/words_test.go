package memory

import (
	"maps"
	"math"
	"path/filepath"
	"testing"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestTextWordsMixedScripts(t *testing.T) {
	got := textWords("用户 HTTPServer2Go数据库の設定 Go logs é École ３").terms
	want := map[string]float64{
		"httpserver2go": 1, "http": 0.7, "server": 0.7, "2": 0.7, "go": 1,
		"数": 0.3, "据": 0.3, "库": 0.3, "設": 0.3, "定": 0.3,
		"数据": 1, "据库": 1, "库の": 0.5, "の設": 0.5, "設定": 1,
		"log": 1, "école": 1, "３": 1,
	}
	if !maps.Equal(got, want) {
		t.Fatalf("tokens = %v, want %v", got, want)
	}
}

func TestTextWordsIdentifierWithChangingByteOffsets(t *testing.T) {
	got := textWords("İndexHTTP2Go").terms
	want := map[string]float64{"indexhttp2go": 1, "index": 0.7, "http": 0.7, "2": 0.7, "go": 0.7}
	if !maps.Equal(got, want) {
		t.Fatalf("tokens = %v, want %v", got, want)
	}
}

func TestRankByWordsCountsEachTermOncePerRow(t *testing.T) {
	rows := []store.WordRow{
		{ID: "first", Content: "lock LOCK WaitLockReleased"},
		{ID: "second", Content: "locks"},
		{ID: "both", Content: "lock wait wait"},
		{ID: "other", Content: "unrelated"},
	}
	hits := rankByWords(textWords("lock wait"), rows)
	if len(hits) != 3 || hits[0].id != "first" || hits[1].id != "both" || hits[2].id != "second" {
		t.Fatalf("unexpected hits or tie order: %v", hits)
	}
	lock, wait := math.Log(1+4.0/3), math.Log(1+4.0/2)
	if hits[0].score != 1 || hits[1].score != 1 || math.Abs(hits[2].score-lock/(lock+wait)) > 1e-12 {
		t.Fatalf("unexpected IDF scores: %v", hits)
	}
}

func TestRankByWordsMixedWeightTie(t *testing.T) {
	rows := []store.WordRow{
		{ID: "mixed", Content: "甲 lock 乙 wait"},
		{ID: "whole", Content: "read write"},
	}
	// Two characters and two identifier parts weigh as much as two whole words.
	q := textWords("甲 乙 LockWait read write")
	for range 32 {
		hits := rankByWords(q, rows)
		if len(hits) != 2 || hits[0].id != "mixed" || hits[0].score != hits[1].score {
			t.Fatalf("mixed weight tie lost: %v", hits)
		}
	}
}

func TestRankByWordsRepeatedFractionalWeights(t *testing.T) {
	rows := []store.WordRow{
		{ID: "mixed", Content: "甲 lock 乙 wait 丙 open"},
		{ID: "whole", Content: "read write file"},
	}
	// Three identifier parts and three characters sum to three whole words.
	hits := rankByWords(textWords("甲 乙 丙 LockWaitOpen read write file"), rows)
	if len(hits) != 2 || hits[0].id != "mixed" || hits[0].score != 0.75 || hits[1].score != 0.75 {
		t.Fatalf("expected a stable tie at 0.75, got %v", hits)
	}
}

// Exercise both search paths without measuring model inference or access writes.
func BenchmarkSearch(b *testing.B) {
	corpus := loadEvalCorpus(b, filepath.Join("testdata", "retrieval_eval.json"))
	vec := make([]float32, 384)
	vec[0] = 1
	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return vec, nil },
	}
	for _, tc := range []struct {
		name string
		emb  Embedder
		vec  []float32
	}{
		{"lexical", nil, nil},
		{"hybrid", emb, vec},
	} {
		b.Run(tc.name, func(b *testing.B) {
			ctx := b.Context()
			db, err := store.Open(":memory:")
			if err != nil {
				b.Fatal(err)
			}
			defer db.Close()
			svc := NewService(db, nil, tc.emb)
			defer svc.Close()
			for i := range 1000 {
				m := corpus.Memories[i%len(corpus.Memories)]
				if _, err := db.CreateMemory(ctx, store.CreateInput{Content: m.Content, ProjectID: m.ProjectID}, tc.vec); err != nil {
					b.Fatal(err)
				}
			}
			record := false
			search := func(q evalQuery) {
				sr, err := svc.Search(ctx, SearchRequest{Query: q.Query, ProjectID: q.ProjectID, Limit: 5, RecordAccess: &record})
				if err != nil || sr.ByWords != (tc.emb == nil) || len(sr.Results) == 0 {
					b.Fatalf("unexpected search result for %s: %v", q.ID, err)
				}
			}
			// Warm both the vector snapshot and the lazily built word index.
			search(corpus.Queries[0])
			search(corpus.Queries[1])
			i := 0
			b.ReportAllocs()
			for b.Loop() {
				search(corpus.Queries[i%len(corpus.Queries)])
				i++
			}
		})
	}
}
