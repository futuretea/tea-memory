package memory

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/store"
)

func TestSleepLayer1ExactExpiredAndProjectIsolation(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.Sleep.LLMEnabled = false

	svc := NewService(db, func() *config.Config { return cfg }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer svc.Close()
	now := time.Date(2026, 6, 15, 4, 0, 0, 0, time.UTC)
	svc.sleep.nowFn = func() time.Time { return now }

	// Two exact duplicates after whitespace/NFC normalization in the same project -> keep higher importance.
	_, _ = svc.Create(ctx, store.CreateInput{
		Content:   "User prefers   Go\nCLIs",
		ProjectID: "repo-a",
		Metadata:  store.MemoryMetadata{Importance: 0.4, Durability: "permanent"},
	})
	winner, _ := svc.Create(ctx, store.CreateInput{
		Content:   "User prefers Go CLIs",
		ProjectID: "repo-a",
		Metadata:  store.MemoryMetadata{Importance: 0.9, Durability: "permanent"},
	})
	// Identical text in another project MUST NOT be collapsed with repo-a.
	otherProj, _ := svc.Create(ctx, store.CreateInput{
		Content:   "User prefers Go CLIs",
		ProjectID: "repo-b",
		Metadata:  store.MemoryMetadata{Importance: 0.5, Durability: "permanent"},
	})
	// Expired temporary memory (explicit expiresAt in the past).
	expTemp, _ := svc.Create(ctx, store.CreateInput{
		Content: "Interview tomorrow",
		Metadata: store.MemoryMetadata{
			Durability: "temporary",
			ExpiresAt:  "2026-06-01T00:00:00Z",
		},
	})
	// Non-expired temporary memory with accessCount > 0 survives.
	activeTemp, _ := svc.Create(ctx, store.CreateInput{
		Content: "Active migration sprint",
		Metadata: store.MemoryMetadata{
			Durability:  "temporary",
			AccessCount: 2,
		},
	})

	// Dry-run preview proposes exact + expired without mutating store or archive.
	preview, err := svc.PreviewSleepCycle(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(preview.ArchiveProposed) != 2 {
		t.Fatalf("expected 2 preview proposals (1 exact + 1 expired), got %+v", preview.ArchiveProposed)
	}
	stBefore, _ := svc.Stats(ctx)
	if stBefore.Total != 5 || stBefore.ArchiveTotal != 0 {
		t.Fatalf("preview mutated store: %+v", stBefore)
	}

	// Real sleep cycle archives exact dup + expired temp.
	run, err := svc.RunSleepCycle(ctx, "manual")
	if err != nil {
		t.Fatal(err)
	}
	if run.Status != "completed" || run.ArchivedExact != 1 || run.ArchivedExpired != 1 {
		t.Fatalf("unexpected sleep run counts: %+v", run)
	}
	if _, err := svc.Get(ctx, winner.Memory.ID); err != nil {
		t.Fatalf("expected higher-importance survivor to remain: %v", err)
	}
	if _, err := svc.Get(ctx, otherProj.Memory.ID); err != nil {
		t.Fatalf("other project duplicate must remain isolated: %v", err)
	}
	if _, err := svc.Get(ctx, activeTemp.Memory.ID); err != nil {
		t.Fatalf("active temp memory must survive: %v", err)
	}
	if _, err := svc.Get(ctx, expTemp.Memory.ID); err == nil {
		t.Fatal("expired temp memory should have been archived")
	}

	// Verify archive restore brings the expired memory back cleanly.
	entries, total, err := svc.ListArchive(ctx, run.ID, 10, 0)
	if err != nil || total != 2 || len(entries) != 2 {
		t.Fatalf("expected 2 archive rows for run %s, got total=%d len=%d err=%v", run.ID, total, len(entries), err)
	}
	restored, err := svc.RestoreArchive(ctx, entries[0].ID)
	if err != nil || restored.Memory == nil {
		t.Fatalf("restore failed: %+v %v", restored, err)
	}
}

func TestSleepCauchySchwarzPruningMatchesBruteForce(t *testing.T) {
	// 32-dim vectors exercise the 4-block Cauchy-Schwarz suffix-norm pruning path (d >= 16).
	mkVec := func(seed float64) []float32 {
		v := make([]float32, 32)
		for i := range v {
			v[i] = float32(math.Sin(seed*float64(i+1)) + 0.1*math.Cos(seed*2+float64(i)))
		}
		return v
	}
	rows := make([]store.EmbeddingRow, 40)
	for i := range rows {
		seed := float64(i)
		if i%5 == 0 && i > 0 {
			seed = float64(i - 1) + 0.01 // intentionally close pair
		}
		rows[i] = store.EmbeddingRow{MemoryID: store.GenerateID(), Vec: mkVec(seed)}
	}
	low := 0.75
	got, err := findSimilarPairs(rows, low, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Brute-force oracle must match identically with zero false negatives.
	var want []simPair
	for i := 0; i < len(rows); i++ {
		for j := i + 1; j < len(rows); j++ {
			s := cosine(rows[i].Vec, rows[j].Vec)
			if !math.IsNaN(s) && s >= low {
				want = append(want, simPair{i: i, j: j, a: rows[i].MemoryID, b: rows[j].MemoryID, sim: s})
			}
		}
	}
	if len(got) != len(want) {
		t.Fatalf("Cauchy-Schwarz pair count mismatch: got %d want %d", len(got), len(want))
	}
	for k := range want {
		if got[k].i != want[k].i || got[k].j != want[k].j {
			t.Fatalf("pair %d mismatch: got (%d,%d) want (%d,%d)", k, got[k].i, got[k].j, want[k].i, want[k].j)
		}
	}
}

func TestSleepLayer2SimilarityLayer3SynthesisAndRestoreMergedTarget(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.98
	cfg.Memory.Sleep.LLMMergeLow = 0.75
	cfg.Memory.Sleep.LLMEnabled = true

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn: func(text string) ([]float32, error) {
			switch {
			case strings.Contains(text, "NearDup"):
				return []float32{1, 0, 0, 0}, nil
			case strings.Contains(text, "GitHub"):
				return []float32{0, 0.90, 0.43, 0}, nil
			case strings.Contains(text, "Discord"):
				return []float32{0, 0.85, 0.52, 0}, nil
			default:
				return []float32{0, 0, 0, 1}, nil
			}
		},
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	// Layer 2 pair (>= 0.98 similarity, no temporal anchors) -> auto similarity_merge.
	nd1, _ := svc.Create(ctx, store.CreateInput{
		Content:  "NearDup fact alpha",
		Metadata: store.MemoryMetadata{Importance: 0.9, Durability: "permanent"},
	})
	nd2, _ := svc.Create(ctx, store.CreateInput{
		Content:  "NearDup fact beta",
		Metadata: store.MemoryMetadata{Importance: 0.3, Durability: "permanent"},
	})

	// Layer 3 pair (similarity ~0.99? wait: 0.90*0.85 + 0.43*0.52 = 0.765 + 0.2236 = 0.988; let's use 0.85 sim!)
	// Update vectors: [0, 0.95, 0.31, 0] vs [0, 0.70, 0.71, 0] -> dot ~0.885 (between 0.75 and 0.98).
	emb.vecFn = func(text string) ([]float32, error) {
		switch {
		case strings.Contains(text, "GitHub"):
			return []float32{0, 0.95, 0.31, 0}, nil
		case strings.Contains(text, "Discord"):
			return []float32{0, 0.70, 0.71, 0}, nil
		default:
			return []float32{0, 0, 0, 1}, nil
		}
	}
	gh, _ := svc.Create(ctx, store.CreateInput{
		Content:   "User's GitHub handle is alex-dev",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Durability: "permanent", AccessCount: 4, Tags: []string{"identity"}},
	})
	dc, _ := svc.Create(ctx, store.CreateInput{
		Content:   "User's Discord handle is alex99",
		ProjectID: "tea-memory",
		Metadata:  store.MemoryMetadata{Durability: "permanent", AccessCount: 2, Tags: []string{"social"}},
	})
	// Different project with identical vector MUST NOT merge into tea-memory cluster.
	otherProj, _ := svc.Create(ctx, store.CreateInput{
		Content:   "User's GitHub handle is other-org",
		ProjectID: "other-repo",
		Metadata:  store.MemoryMetadata{Durability: "permanent"},
	})

	svc.LLM = &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, req llm.Request) (*llm.Response, error) {
			return &llm.Response{
				Text: `{
					"delete": ["` + gh.Memory.ID + `", "` + dc.Memory.ID + `"],
					"synthesize": [{"content": "User handles: GitHub alex-dev, Discord alex99.", "durability": "permanent"}]
				}`,
				Usage: llm.Usage{InputTokens: 120, OutputTokens: 35},
			}, nil
		},
	}

	run, err := svc.RunSleepCycle(ctx, "manual")
	if err != nil {
		t.Fatal(err)
	}
	if run.Status != "completed" || run.ArchivedSimilarity != 1 || run.ArchivedLLM != 2 || run.InputTokens != 120 || run.OutputTokens != 35 {
		t.Fatalf("unexpected sleep run result: %+v", run)
	}
	if _, err := svc.Get(ctx, nd1.Memory.ID); err != nil {
		t.Fatalf("expected nd1 survivor: %v", err)
	}
	if _, err := svc.Get(ctx, nd2.Memory.ID); err == nil {
		t.Fatal("expected nd2 archived by similarity_merge")
	}
	if _, err := svc.Get(ctx, otherProj.Memory.ID); err != nil {
		t.Fatalf("other-repo memory must not be merged across projects: %v", err)
	}

	// Verify restored llm_merge archive entry links to the synthesized survivor memory.
	entries, _, err := svc.ListArchive(ctx, run.ID, 10, 0)
	if err != nil {
		t.Fatal(err)
	}
	var llmEntry *store.ArchiveEntry
	for i := range entries {
		if entries[i].ArchivedReason == "llm_merge" {
			llmEntry = &entries[i]
			break
		}
	}
	if llmEntry == nil || llmEntry.MergedInto == "" {
		t.Fatalf("expected llm_merge archive entry with mergedInto, got %+v", entries)
	}
	restored, err := svc.RestoreArchive(ctx, llmEntry.ID)
	if err != nil {
		t.Fatal(err)
	}
	if restored.MergedTarget == nil || !strings.Contains(restored.MergedTarget.Content, "alex-dev") || restored.MergedTarget.Metadata.AccessCount != 4 {
		t.Fatalf("expected mergedTarget survivor with preserved max accessCount=4, got %+v", restored.MergedTarget)
	}
}

func TestSleepSchedulerBackoffAndHealInterruptedRuns(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.Sleep.DailyTime = "03:00"
	cfg.Memory.Sleep.LLMEnabled = false

	// Seed an interrupted 'running' run from a previous crash.
	if err := db.CreateSleepRun(ctx, "crashed-1", "scheduled", "2026-06-14T03:00:00.000Z"); err != nil {
		t.Fatal(err)
	}
	healed, err := db.HealInterruptedSleepRuns(ctx)
	if err != nil || healed != 1 {
		t.Fatalf("expected 1 healed run, got %d err=%v", healed, err)
	}
	got, err := db.GetSleepRun(ctx, "crashed-1")
	if err != nil || got.Status != "failed" || got.Error != "interrupted" {
		t.Fatalf("unexpected healed run state: %+v err=%v", got, err)
	}

	// Verify 3 failures today triggers backoff.
	today := time.Date(2026, 6, 15, 5, 0, 0, 0, time.Local)
	todayISO := FormatISO(today)
	failedRuns := []store.SleepRun{
		{Status: "failed", StartedAt: todayISO},
		{Status: "failed", StartedAt: todayISO},
		{Status: "failed", StartedAt: todayISO},
	}
	if !shouldSleepBackOff(failedRuns, localDateKey(today), sleepBackoffThreshold) {
		t.Fatal("expected 3 consecutive failures today to trigger backoff")
	}

	// Scheduler tick after 03:00 executes one scheduled run and skips a second tick on the same day.
	svc := NewService(db, func() *config.Config { return cfg }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer svc.Close()
	svc.sleep.nowFn = func() time.Time { return today }
	svc.sleepSchedulerTick(ctx)
	svc.sleepSchedulerTick(ctx) // idempotent same day

	runs, err := svc.ListSleepRuns(ctx, 10)
	if err != nil {
		t.Fatal(err)
	}
	scheduledCount := 0
	for _, r := range runs {
		if r.Trigger == "scheduled" && r.Status == "completed" {
			scheduledCount++
		}
	}
	if scheduledCount != 1 {
		t.Fatalf("expected exactly 1 completed scheduled run today, got %d (%+v)", scheduledCount, runs)
	}
}

func TestSleepDryRunDoesNotDoubleProposeAndSubsetProvenanceIsIsolated(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.99
	cfg.Memory.Sleep.LLMMergeLow = 0.75
	cfg.Memory.Sleep.LLMEnabled = true

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn:    func(string) ([]float32, error) { return []float32{1, 0, 0, 0}, nil },
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	// Two exact duplicates with identical vectors: Layer 1 dry-run proposes 1 exact_dup,
	// so Layer 2/3 must NOT see the proposed duplicate again.
	_, _ = svc.Create(ctx, store.CreateInput{
		Content:  "User likes Go",
		Metadata: store.MemoryMetadata{Importance: 0.9, Durability: "permanent"},
	})
	_, _ = svc.Create(ctx, store.CreateInput{
		Content:  "User   likes   Go",
		Metadata: store.MemoryMetadata{Importance: 0.2, Durability: "permanent"},
	})
	// Expired exact duplicate temp memory must only be proposed once (not both exact_dup and expired).
	_, _ = svc.Create(ctx, store.CreateInput{
		Content:  "Expired task",
		Metadata: store.MemoryMetadata{Durability: "temporary", ExpiresAt: "2020-01-01T00:00:00Z"},
	})

	llmCalls := 0
	svc.LLM = &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, _ llm.Request) (*llm.Response, error) {
			llmCalls++
			return &llm.Response{Text: `{"delete": [], "synthesize": []}`}, nil
		},
	}

	preview, err := svc.PreviewSleepCycle(ctx)
	if err != nil {
		t.Fatal(err)
	}
	// Only 1 exact_dup + 1 expired should be proposed, and no duplicate similarity_merge!
	if len(preview.ArchiveProposed) != 2 || llmCalls != 0 {
		t.Fatalf("expected 2 unique preview proposals and 0 LLM calls, got proposals=%+v llmCalls=%d", preview.ArchiveProposed, llmCalls)
	}

	// Subset synthesis provenance test: unrelated kept memory's anchors/tags must NOT leak into synthesis.
	db2 := openTestDB(t)
	svc2 := NewService(db2, func() *config.Config { return cfg }, &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn: func(text string) ([]float32, error) {
			switch {
			case strings.Contains(text, "GitHub"):
				return []float32{0.95, 0.31, 0, 0}, nil
			case strings.Contains(text, "Discord"):
				return []float32{0.85, 0.52, 0, 0}, nil
			default:
				return []float32{0.88, 0.47, 0, 0}, nil
			}
		},
	})
	defer svc2.Close()

	a, _ := svc2.Create(ctx, store.CreateInput{
		Content: "GitHub is alex",
		Metadata: store.MemoryMetadata{
			Tags:          []string{"handles"},
			OriginAnchors: []store.OriginAnchor{{MessageID: "ma", SentAt: "2026-05-01T10:00:00Z", TimeZone: "UTC"}},
		},
	})
	b, _ := svc2.Create(ctx, store.CreateInput{
		Content: "Discord is alex99",
		Metadata: store.MemoryMetadata{
			Tags:          []string{"chat"},
			OriginAnchors: []store.OriginAnchor{{MessageID: "mb", SentAt: "2026-05-02T10:00:00Z", TimeZone: "UTC"}},
		},
	})
	unrelated, _ := svc2.Create(ctx, store.CreateInput{
		Content: "Unrelated high-rank memory kept untouched",
		Metadata: store.MemoryMetadata{
			Importance:    0.99,
			Tags:          []string{"unrelated-tag"},
			OriginAnchors: []store.OriginAnchor{{MessageID: "munrel", SentAt: "2025-01-01T00:00:00Z", TimeZone: "UTC"}},
		},
	})
	svc2.LLM = &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, _ llm.Request) (*llm.Response, error) {
			// Include an unrelated JSON snippet before the real merge payload to verify strict schema matching.
			return &llm.Response{Text: `Note {"info":"ignored"} then {"delete":["` + a.Memory.ID + `","` + b.Memory.ID + `"],"synthesize":[{"content":"Handles: GitHub alex, Discord alex99","durability":"permanent"}]}`}, nil
		},
	}

	run2, err := svc2.RunSleepCycle(ctx, "manual")
	if err != nil || run2.ArchivedLLM != 2 {
		t.Fatalf("expected 2 archived in subset merge, got %+v err=%v", run2, err)
	}
	if _, err := svc2.Get(ctx, unrelated.Memory.ID); err != nil {
		t.Fatalf("unrelated memory must remain: %v", err)
	}
	allMems, _, _ := svc2.List(ctx, store.ListFilter{Limit: 10})
	var synthMem *store.Memory
	for i := range allMems {
		if strings.Contains(allMems[i].Content, "Handles: GitHub alex") {
			synthMem = &allMems[i]
			break
		}
	}
	if synthMem == nil {
		t.Fatalf("synthesized memory not found in %+v", allMems)
	}
	for _, tag := range synthMem.Metadata.Tags {
		if tag == "unrelated-tag" {
			t.Fatalf("unrelated kept memory tag leaked into synthesis: %+v", synthMem.Metadata.Tags)
		}
	}
	for _, anc := range synthMem.Metadata.OriginAnchors {
		if anc.MessageID == "munrel" {
			t.Fatalf("unrelated kept memory anchor leaked into synthesis: %+v", synthMem.Metadata.OriginAnchors)
		}
	}
}

func TestSleepMutualExclusionWithRebuildAndZeroWipeGuard(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.Sleep.LLMEnabled = true
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.99

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn: func(text string) ([]float32, error) {
			if strings.Contains(text, "one") {
				return []float32{0.95, 0.31}, nil
			}
			return []float32{0.70, 0.71}, nil
		},
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	m1, _ := svc.Create(ctx, store.CreateInput{Content: "Fact one"})
	m2, _ := svc.Create(ctx, store.CreateInput{Content: "Fact two"})

	// While sleep is running inside LLM call, RebuildEmbeddings MUST be rejected and a second
	// RunSleepCycle MUST return the running row (not a stale historical run) or error.
	entered := make(chan struct{})
	release := make(chan struct{})
	svc.LLM = &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, _ llm.Request) (*llm.Response, error) {
			close(entered)
			<-release
			// Attempt to wipe entire cluster with zero synthesis -> MUST be blocked!
			return &llm.Response{Text: `{"delete": ["` + m1.Memory.ID + `", "` + m2.Memory.ID + `"], "synthesize": []}`}, nil
		},
	}

	done := make(chan *store.SleepRun, 1)
	go func() {
		r, _ := svc.RunSleepCycle(ctx, "manual")
		done <- r
	}()
	<-entered

	if err := svc.RebuildEmbeddings(ctx); err == nil {
		t.Fatal("expected RebuildEmbeddings to be rejected while sleep cycle is active")
	}
	busyRun, err := svc.RunSleepCycle(ctx, "manual")
	if err != nil || busyRun == nil || busyRun.Status != "running" {
		t.Fatalf("expected busy RunSleepCycle to return active running row, got run=%+v err=%v", busyRun, err)
	}
	close(release)
	final := <-done
	if final == nil || final.Status != "completed" || final.ArchivedLLM != 0 {
		t.Fatalf("expected zero-wipe guard to abort archival, got %+v", final)
	}
	if _, err := svc.Get(ctx, m1.Memory.ID); err != nil {
		t.Fatalf("m1 was wiped despite zero-wipe guard: %v", err)
	}
	if _, err := svc.Get(ctx, m2.Memory.ID); err != nil {
		t.Fatalf("m2 was wiped despite zero-wipe guard: %v", err)
	}
}

func TestStartSleepCycleAsyncVisibilityMutualExclusionAndInitRollback(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	cfg.Memory.Sleep.LLMEnabled = true
	cfg.Memory.Sleep.SimilarityMergeThreshold = 0.99

	emb := &fakeEmbedder{
		provider: &embeddings.Provider{Type: "local", Model: "fake"},
		vecFn: func(text string) ([]float32, error) {
			if strings.Contains(text, "alpha") {
				return []float32{0.95, 0.31}, nil
			}
			return []float32{0.70, 0.71}, nil
		},
	}
	svc := NewService(db, func() *config.Config { return cfg }, emb)
	defer svc.Close()

	_, _ = svc.Create(ctx, store.CreateInput{Content: "Fact alpha"})
	_, _ = svc.Create(ctx, store.CreateInput{Content: "Fact beta"})

	entered := make(chan struct{})
	release := make(chan struct{})
	svc.LLM = &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, _ llm.Request) (*llm.Response, error) {
			close(entered)
			<-release
			return &llm.Response{Text: `{"delete": [], "synthesize": []}`}, nil
		},
	}

	run, err := svc.StartSleepCycle("manual")
	if err != nil {
		t.Fatalf("StartSleepCycle failed: %v", err)
	}
	if run == nil || run.ID == "" || run.Status != "running" {
		t.Fatalf("expected synchronous running row, got %+v", run)
	}
	// Immediately visible in SQLite before background layers complete.
	dbRow, err := db.GetSleepRun(ctx, run.ID)
	if err != nil || dbRow.Status != "running" {
		t.Fatalf("expected running row persisted synchronously in DB, got %+v err=%v", dbRow, err)
	}

	<-entered

	// Concurrent StartSleepCycle returns *SleepBusyError carrying active RunID; StartRebuild returns ErrSleepBusy.
	_, err = svc.StartSleepCycle("manual")
	var busyErr *SleepBusyError
	if !errors.As(err, &busyErr) || !errors.Is(err, ErrSleepBusy) || busyErr.RunID != run.ID {
		t.Fatalf("expected *SleepBusyError with RunID=%s, got %v", run.ID, err)
	}
	if _, err := svc.StartRebuild(); !errors.Is(err, ErrSleepBusy) {
		t.Fatalf("expected ErrSleepBusy from StartRebuild during active sleep, got %v", err)
	}

	close(release)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		st, err := svc.SleepStatus(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if !st.Sleeping {
			// FinishSleepRun MUST have committed before Sleeping turns false.
			if st.LastRun == nil || st.LastRun.ID != run.ID || st.LastRun.Status != "completed" {
				t.Fatalf("Sleeping became false before FinishSleepRun committed: %+v", st)
			}
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	st, _ := svc.SleepStatus(ctx)
	if st.Sleeping || st.LastRun == nil || st.LastRun.Status != "completed" {
		t.Fatalf("expected completed sleep run, got %+v", st)
	}

	// Init failure rollback: if DB fails during CreateSleepRun, sleep lock must not leak.
	closedDB := openTestDB(t)
	_ = closedDB.Close()
	brokenSvc := NewService(closedDB, func() *config.Config { return cfg }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer brokenSvc.Close()
	if _, err := brokenSvc.StartSleepCycle("manual"); err == nil {
		t.Fatal("expected error when CreateSleepRun fails on closed DB")
	}
	if brokenSvc.isSleeping() {
		t.Fatal("sleep lock leaked after CreateSleepRun failure")
	}

	svc.Close()
	if _, err := svc.StartSleepCycle("manual"); !errors.Is(err, ErrServiceClosed) {
		t.Fatalf("expected ErrServiceClosed after Close, got %v", err)
	}
}

func TestRunSleepCyclePreCancelledContextCreatesNoRow(t *testing.T) {
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())
	svc := NewService(db, func() *config.Config { return cfg }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer svc.Close()

	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()

	run, err := svc.RunSleepCycle(cancelledCtx, "manual")
	if !errors.Is(err, context.Canceled) || run != nil {
		t.Fatalf("expected (nil, context.Canceled) for pre-cancelled ctx, got run=%+v err=%v", run, err)
	}
	runs, err := db.ListSleepRuns(context.Background(), 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(runs) != 0 {
		t.Fatalf("expected zero persisted sleep run rows for pre-cancelled ctx, got %+v", runs)
	}
}
