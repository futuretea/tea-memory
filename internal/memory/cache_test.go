package memory

import (
	"errors"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestRetrieveReusesVectorsAcrossAccessWrites(t *testing.T) {
	ctx := t.Context()
	db := openTestDB(t)
	vec := []float32{1, 0}
	m, err := db.CreateMemory(ctx, store.CreateInput{Content: "cache test"}, vec)
	if err != nil {
		t.Fatal(err)
	}
	svc := NewService(db, nil, &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return vec, nil },
	})
	defer svc.Close()
	var first *embedSnapshot
	for i := range 3 {
		result, err := svc.Retrieve(ctx, RetrieveRequest{Message: "cache", Limit: 1})
		if err != nil || result.ByWords || len(result.UsedMemories) != 1 || result.UsedMemories[0].ID != m.ID {
			t.Fatalf("retrieve: %+v, err=%v", result, err)
		}
		if i == 0 {
			first = svc.cache.snap
		} else if first == nil || svc.cache.snap != first {
			t.Fatal("recording a hit reloaded the vector snapshot")
		}
	}
	got, err := db.GetMemory(ctx, m.ID)
	if err != nil || got.Metadata.AccessCount != 3 || got.Metadata.LastAccessedAt == "" {
		t.Fatalf("access metadata: %+v, err=%v", got, err)
	}
}

func TestVectorCacheCommittedChanges(t *testing.T) {
	for _, mode := range []string{"file", "memory"} {
		t.Run(mode, func(t *testing.T) {
			path := ":memory:"
			if mode == "file" {
				path = filepath.Join(t.TempDir(), "memory.db")
			}
			db, err := store.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			writer := db
			if mode == "file" {
				writer, err = store.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer writer.Close()
			}
			checkVectorCommits(t, db, writer)
		})
	}
}

func checkVectorCommits(t *testing.T, db, writer *store.DB) {
	t.Helper()
	ctx := t.Context()
	var cache embedCache
	defer cache.close()
	load := func() *embedSnapshot {
		snap, err := cache.load(ctx, db.SQL(), 2)
		if err != nil {
			t.Fatal(err)
		}
		return snap
	}
	m, err := writer.CreateMemory(ctx, store.CreateInput{Content: "first"}, []float32{1, 0})
	if err != nil {
		t.Fatal(err)
	}
	first := load()
	if err := writer.BumpAccessCounts(ctx, []string{m.ID}); err != nil {
		t.Fatal(err)
	}
	if load() != first {
		t.Fatal("metadata-only write discarded the snapshot")
	}
	// Neither the timestamp, row count nor dimensions change on this update.
	update := func(tx *store.Tx) error {
		_, err := tx.ExecContext(ctx, `UPDATE memory_embeddings SET embedding = ? WHERE memory_id = ?`,
			store.EncodeVector([]float32{0, 1}), m.ID)
		return err
	}
	rollback := errors.New("rollback")
	err = writer.WriteTx(ctx, func(tx *store.Tx) error {
		if err := update(tx); err != nil {
			return err
		}
		return rollback
	})
	if !errors.Is(err, rollback) || load() != first {
		t.Fatalf("rolled-back update invalidated the snapshot: %v", err)
	}
	if err := writer.WriteTx(ctx, update); err != nil {
		t.Fatal(err)
	}
	if err := writer.BumpAccessCounts(ctx, []string{m.ID}); err != nil {
		t.Fatal(err)
	}
	if got := load(); got == first || got.vecs[1] != 1 || first.vecs[1] != 0 {
		t.Fatal("committed vector replacement was lost or mutated an in-use snapshot")
	}
	if err := writer.DeleteMemory(ctx, m.ID); err != nil {
		t.Fatal(err)
	}
	if len(load().ids) != 0 {
		t.Fatal("deleted vector still cached")
	}
}

func TestHybridCosinePreservesExactThresholdAndOrder(t *testing.T) {
	query := []float32{0.9, -3.1, 0.000001, 1.8}
	first := []float32{2.7, -0.5, 0.2, 2.1}
	second := []float32{2.7, -0.5, 0.2, 2.100001}
	// Use the original single-pass formula as a scoring oracle.
	score := func(v []float32) float64 {
		var dot, a, b float64
		for i, value := range v {
			x, y := float64(value), float64(query[i])
			dot += x * y
			a += x * x
			b += y * y
		}
		return dot / math.Sqrt(a*b)
	}
	snap := &embedSnapshot{dim: len(query), ids: []string{"a", "b"}, vecs: append(first, second...)}
	want := []scoredID{{"b", score(second)}, {"a", score(first)}}
	for n, threshold := range []float64{want[1].score, math.Nextafter(want[1].score, 1)} {
		got := scoreSnapshotHybrid(snap, query, nil, 0, threshold, 2)
		if !slices.Equal(got, want[:2-n]) {
			t.Fatalf("threshold %v: got %v, want %v", threshold, got, want[:2-n])
		}
	}
}

func TestMalformedVectorForcesFallbackAndCanBeRepaired(t *testing.T) {
	ctx := t.Context()
	db := openTestDB(t)
	var cache embedCache
	defer cache.close()
	vec := []float32{1, 0}
	m, err := db.CreateMemory(ctx, store.CreateInput{Content: "vector"}, vec)
	if err != nil {
		t.Fatal(err)
	}
	set := func(blob []byte) {
		t.Helper()
		if err := db.WriteTx(ctx, func(tx *store.Tx) error {
			_, err := tx.ExecContext(ctx, `UPDATE memory_embeddings SET embedding = ? WHERE memory_id = ?`, blob, m.ID)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	for _, blob := range [][]byte{make([]byte, 9), store.EncodeVector([]float32{1})} {
		set(blob)
		_, err := cache.search(ctx, db.SQL(), vec, 0, 1)
		var mismatch *errDimMismatch
		if !errors.As(err, &mismatch) || !mismatch.mixed {
			t.Fatalf("expected lexical fallback for %d bytes, got %v", len(blob), err)
		}
	}
	set(store.EncodeVector(vec))
	hits, err := cache.search(ctx, db.SQL(), vec, 0, 1)
	if err != nil || len(hits) != 1 || hits[0].id != m.ID || hits[0].score != 1 {
		t.Fatalf("repaired snapshot: %v, err=%v", hits, err)
	}
}

// Measure actual file-backed recall including access writes, plus a forced
// snapshot reload and the hot scoring loop without model inference.
func BenchmarkVectorCache(b *testing.B) {
	ctx := b.Context()
	db, err := store.Open(filepath.Join(b.TempDir(), "memory.db"))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	corpus := loadEvalCorpus(b, filepath.Join("testdata", "retrieval_eval.json"))
	vec := make([]float32, 384)
	vec[0] = 1
	seedVectorCache(b, db, corpus, vec)
	svc := NewService(db, nil, &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return vec, nil },
	})
	defer svc.Close()
	snap, err := svc.cache.load(ctx, db.SQL(), len(vec))
	if err != nil {
		b.Fatal(err)
	}
	b.Run("retrieve", func(b *testing.B) {
		i := 0
		b.ReportAllocs()
		for b.Loop() {
			q := corpus.Queries[i%len(corpus.Queries)]
			r, err := svc.Retrieve(ctx, RetrieveRequest{Message: q.Query, ProjectID: q.ProjectID, Limit: 5})
			if err != nil || r.ByWords || len(r.UsedMemories) == 0 {
				b.Fatalf("retrieve %s failed: %v", q.ID, err)
			}
			i++
		}
	})
	b.Run("score", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			scoreSnapshotHybrid(snap, vec, nil, 0, 0, 5)
		}
	})
	b.Run("reload", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			svc.cache.invalidate()
			if _, err := svc.cache.load(ctx, db.SQL(), len(vec)); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func seedVectorCache(b *testing.B, db *store.DB, corpus evalCorpus, vec []float32) {
	b.Helper()
	ctx := b.Context()
	if err := db.WriteTx(ctx, func(tx *store.Tx) error {
		for i := range 1000 {
			m := corpus.Memories[i%len(corpus.Memories)]
			if _, err := store.InsertMemoryTx(ctx, tx, store.CreateInput{Content: m.Content, ProjectID: m.ProjectID}, vec); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		b.Fatal(err)
	}
}
