package store

import (
	"context"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestStoreCRUDRedactionAndArchiveRestore(t *testing.T) {
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	vec := []float32{0.6, 0.8}
	m, err := db.CreateMemory(ctx, CreateInput{
		Content:   "User prefers Go; key sk-proj-abcdefghijklmnopqrstuvwxyz123456",
		Metadata:  MemoryMetadata{Source: "manual", Tags: []string{"lang"}, Durability: "permanent"},
		ProjectID: "proj-a",
		AgentID:   "tea",
		UserID:    "u1",
	}, vec)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(m.Content, "sk-proj-") {
		t.Fatalf("expected secret redacted on insert, got %q", m.Content)
	}

	got, err := db.GetMemory(ctx, m.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got.ProjectID != "proj-a" || got.AgentID != "tea" || got.UserID != "u1" {
		t.Fatalf("unexpected scope fields: %+v", got)
	}

	if err := db.BumpAccessCounts(ctx, []string{m.ID}); err != nil {
		t.Fatal(err)
	}
	got, _ = db.GetMemory(ctx, m.ID)
	if got.Metadata.AccessCount != 1 || got.Metadata.LastAccessedAt == "" {
		t.Fatalf("expected access count bumped, got %+v", got.Metadata)
	}

	// Update without vector drops stale vector when content changes.
	newText := "User switched to Rust"
	updated, err := db.UpdateMemory(ctx, m.ID, UpdateInput{Content: &newText}, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if updated.Content != newText {
		t.Fatalf("unexpected updated content: %q", updated.Content)
	}
	missing, err := db.WithoutVectors(ctx, 10)
	if err != nil || len(missing) != 1 || missing[0].ID != m.ID {
		t.Fatalf("expected updated memory to need vector backfill, got %+v err=%v", missing, err)
	}

	// Archive and restore.
	archived, err := db.ArchiveMemories(ctx, []string{m.ID}, "exact_dup", "run-1", "")
	if err != nil || archived != 1 {
		t.Fatalf("ArchiveMemories = (%d, %v)", archived, err)
	}
	items, total, err := db.ListArchive(ctx, "", 10, 0)
	if err != nil || total != 1 || len(items) != 1 {
		t.Fatalf("ListArchive = (%d, %d, %v)", len(items), total, err)
	}
	restored, _, err := db.RestoreArchive(ctx, items[0].ID, vec)
	if err != nil {
		t.Fatal(err)
	}
	if restored.Content != newText || restored.ProjectID != "proj-a" {
		t.Fatalf("unexpected restored memory: %+v", restored)
	}

	st, err := db.GetStats(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if st.Total != 1 || st.WithVectors != 1 || st.ArchiveTotal != 0 {
		t.Fatalf("unexpected stats: %+v", st)
	}
}

func TestGetMemoriesByIDsKeepsRowsIndependent(t *testing.T) {
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var ids []string
	want := map[string]Memory{}
	for _, in := range []CreateInput{
		{Content: "scoped", ThreadID: "thread", MessageID: "message", AgentID: "agent", UserID: "user", ProjectID: "project",
			Metadata: MemoryMetadata{Tags: []string{"one"}, Extra: map[string]any{"key": "value"}}},
		{Content: "global"},
		{Content: "other", Metadata: MemoryMetadata{Tags: []string{"two"}}},
	} {
		m, err := db.CreateMemory(t.Context(), in, nil)
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, m.ID)
		want[m.ID] = *m
	}
	got, err := db.GetMemoriesByIDs(t.Context(), append(ids, "missing", ids[0]))
	if err != nil || len(got) != len(want) {
		t.Fatalf("batch read returned %d rows, err=%v", len(got), err)
	}
	for _, m := range got {
		if !reflect.DeepEqual(m, want[m.ID]) {
			t.Fatalf("got %+v, want %+v", m, want[m.ID])
		}
		delete(want, m.ID)
	}
}

func TestVectorEncodeDecodeRoundtrip(t *testing.T) {
	in := []float32{0.125, -0.5, 1.0, 0.0}
	out, ok := DecodeVector(EncodeVector(in))
	if !ok || len(out) != len(in) {
		t.Fatalf("decode failed: ok=%v len=%d", ok, len(out))
	}
	for i := range in {
		if out[i] != in[i] {
			t.Fatalf("mismatch at %d: %v != %v", i, out[i], in[i])
		}
	}
}
