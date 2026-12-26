package memory

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"testing/synctest"

	"github.com/futuretea/tea-memory/internal/store"
)

func TestWordIndexMatchesScan(t *testing.T) {
	ctx := t.Context()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	svc := NewService(db, nil, nil)
	defer svc.Close()
	for _, content := range []string{
		"unrelated", "lock LOCK WaitLockReleased", "locks", "lock wait wait",
		"甲 lock 乙 wait 丙 open", "read write file", "读取认证信息和凭据", "读取配置文件",
		"service API documentation", "service apiKey", "service key", "service API token",
		"HTTPServer2Go数据库の設定", "job cancellation 取消", "job cancel", "cancellation",
		"before_agent_start", "after_agent_start schedules work", "unrelated",
	} {
		if _, err := db.CreateMemory(ctx, store.CreateInput{Content: content}, nil); err != nil {
			t.Fatal(err)
		}
	}
	rows, err := svc.readWordRows(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, query := range []string{
		"lock wait", "service API token", "lock wait", "甲 乙 丙 LockWaitOpen read write file",
		"读取登录凭证", "HTTPServer2Go数据库の設定", "job cancel", "How does before_agent_start work?",
		"unknown", "the and or",
	} {
		q := textWords(query)
		got, err := svc.rankedWords(ctx, q, 1, wordLookup) // Deliberately underestimate the corpus size.
		if want := rankByWords(q, rows); err != nil || !slices.Equal(got, want) {
			t.Fatalf("%q: got %v, want %v, err=%v", query, got, want, err)
		}
		if (svc.words.postings != nil) != (i > 0) {
			t.Fatalf("unexpected index state on query %d", i)
		}
	}
}

func TestWordIndexExternalCommits(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), "memory.db")
	db, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	writer, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Close()
	svc := NewService(db, nil, nil)
	defer svc.Close()
	first, err := writer.CreateMemory(ctx, store.CreateInput{Content: "quartz"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	check := func(query string, ids ...string) {
		t.Helper()
		for range 2 { // Check both the first read after a change and the indexed read.
			hits, err := svc.rankedWords(ctx, textWords(query), 0, wordLookup)
			if err != nil || len(hits) != len(ids) {
				t.Fatalf("%q: got %v, want %v, err=%v", query, hits, ids, err)
			}
			for i, id := range ids {
				if hits[i].id != id {
					t.Fatalf("%q: got %v, want %v", query, hits, ids)
				}
			}
		}
	}
	check("quartz", first.ID)
	checkWordIndexUpdate(t, svc, writer, first.ID)
	check("quartz")
	check("basalt", first.ID)
	second, err := writer.CreateMemory(ctx, store.CreateInput{Content: "basalt granite"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range []struct{ sql, firstID, secondID string }{
		{`UPDATE memories SET created_at = '2026-01-01'`, first.ID, second.ID},
		{`UPDATE memories SET rowid = 3 WHERE rowid = 1`, second.ID, first.ID},
		{`UPDATE memories SET created_at = '2026-01-02' WHERE rowid = 3`, first.ID, second.ID},
	} {
		if err := writer.WriteTx(ctx, func(tx *store.Tx) error {
			_, err := tx.ExecContext(ctx, change.sql)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		check("granite", second.ID)
		check("basalt", change.firstID, change.secondID)
	}
	if err := writer.DeleteMemory(ctx, second.ID); err != nil {
		t.Fatal(err)
	}
	check("basalt", first.ID)
	checkWordIndexArchive(t, writer, first.ID, check)
}

func checkWordIndexArchive(t *testing.T, writer *store.DB, id string, check func(string, ...string)) {
	t.Helper()
	ctx := t.Context()
	if n, err := writer.ArchiveMemories(ctx, []string{id}, "test", "test", ""); err != nil || n != 1 {
		t.Fatalf("archived %d: %v", n, err)
	}
	check("basalt")
	entries, n, err := writer.ListArchive(ctx, "", 1, 0)
	if err != nil || n != 1 || len(entries) != 1 {
		t.Fatalf("archive count %d: %v", n, err)
	}
	restored, _, err := writer.RestoreArchive(ctx, entries[0].ID, nil)
	if err != nil {
		t.Fatal(err)
	}
	check("basalt", restored.ID)
}

func checkWordIndexUpdate(t *testing.T, svc *Service, writer *store.DB, id string) {
	t.Helper()
	ctx := t.Context()
	before := svc.words.postings["quartz"]
	if err := writer.BumpAccessCounts(ctx, []string{id}); err != nil {
		t.Fatal(err)
	}
	// Neither the timestamp nor the number of rows changes.
	update := func(tx *store.Tx) error {
		_, err := tx.ExecContext(ctx, `UPDATE memories SET content = 'basalt' WHERE id = ?`, id)
		return err
	}
	rollback := errors.New("rollback")
	err := writer.WriteTx(ctx, func(tx *store.Tx) error {
		if err := update(tx); err != nil {
			return err
		}
		return rollback
	})
	if !errors.Is(err, rollback) {
		t.Fatal(err)
	}
	if hits := svc.lexicalHits(ctx, "quartz", 1); len(hits) != 1 || hits[0].id != id {
		t.Fatalf("rollback changed hits: %v", hits)
	}
	after := svc.words.postings["quartz"]
	if before == nil || after != before {
		t.Fatal("access write or rollback discarded the index")
	}
	if err := writer.WriteTx(ctx, update); err != nil {
		t.Fatal(err)
	}
}

func TestWordIndexOverBudget(t *testing.T) {
	ctx := t.Context()
	svc := NewService(openTestDB(t), nil, nil)
	defer svc.Close()
	m, err := svc.DB.CreateMemory(ctx, store.CreateInput{Content: "quartz basalt"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.rankedWords(ctx, textWords("quartz"), 1, wordLookup); err != nil {
		t.Fatal(err)
	}
	// Force the index to run out of space without a large fixture.
	svc.words.buildBudget = 1
	for range 2 {
		hits, err := svc.rankedWords(ctx, textWords("basalt"), 1, wordLookup)
		if err != nil || len(hits) != 1 || hits[0].id != m.ID || svc.words.postings != nil {
			t.Fatalf("expected a complete scan, got %v, err=%v", hits, err)
		}
	}
}

// Pause at a cancellation check in buildPostings, after the builder has
// claimed the corpus. This avoids depending on corpus size or wall time.
type pausedBuild struct {
	context.Context
	resume chan struct{}
}

func (p pausedBuild) Err() error {
	<-p.resume
	return p.Context.Err()
}

func TestWordIndexCancelledBuild(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		svc := NewService(nil, nil, nil)
		defer svc.Close()
		rows := []store.WordRow{{ID: "one", Content: "quartz"}}
		ctx := t.Context()
		checkScan := func() {
			t.Helper()
			if index, err := svc.indexedPostings(ctx, rows, wordLookup); index != nil || err != nil {
				t.Fatalf("expected direct scan, got index=%v, err=%v", index, err)
			}
		}
		checkScan()
		build, cancel := context.WithCancel(ctx)
		resume := make(chan struct{})
		go func() {
			index, err := svc.indexedPostings(pausedBuild{build, resume}, rows, wordLookup)
			if index != nil || !errors.Is(err, context.Canceled) {
				t.Errorf("cancelled build: %v, err=%v", index, err)
			}
		}()
		synctest.Wait()
		checkScan() // No waiting on the builder.
		cancel()
		close(resume)
		synctest.Wait()
		checkScan() // No repeated timeout on unchanged rows.
		changed := []store.WordRow{{ID: "one", Content: "basalt"}}
		if _, err := svc.indexedPostings(ctx, changed, wordLookup); err != nil {
			t.Fatal(err)
		}
		if index, err := svc.indexedPostings(ctx, changed, wordLookup); err != nil || index["basalt"] == nil {
			t.Fatalf("new corpus not indexed: %v, err=%v", index, err)
		}
	})
}

func TestWordIndexBuildAndClose(t *testing.T) {
	ctx := t.Context()
	rows := []store.WordRow{{ID: "a", Content: "quartz"}, {ID: "b", Content: "basalt"}}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if partial, err := buildPostings(cancelled, rows, wordCacheBudget); !errors.Is(err, context.Canceled) || partial != nil {
		t.Fatalf("cancelled build: %v, err=%v", partial, err)
	}
	svc := NewService(openTestDB(t), nil, nil)
	defer svc.Close()
	for _, row := range rows {
		if _, err := svc.DB.CreateMemory(ctx, store.CreateInput{Content: row.Content}, nil); err != nil {
			t.Fatal(err)
		}
	}
	var wg sync.WaitGroup
	for i := range 12 {
		wg.Go(func() {
			for range 4 {
				q := textWords(rows[i%2].Content)
				if hits, err := svc.rankedWords(ctx, q, 2, wordLookup); err != nil || len(hits) != 1 || hits[0].score != 1 {
					t.Errorf("concurrent search: %v, err=%v", hits, err)
				}
			}
		})
	}
	wg.Wait()
	if svc.words.postings == nil {
		t.Fatal("concurrent searches did not build the index")
	}
	svc.Close()
	// A read that finished after Close must not publish a new snapshot.
	if _, err := svc.indexedPostings(ctx, rows, wordLookup); err != nil || svc.words.postings != nil || svc.words.rows != nil {
		t.Fatalf("cache retained after Close: %v", err)
	}
}
