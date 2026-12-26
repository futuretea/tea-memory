package memory

import (
	"context"
	"errors"
	"log"
	"sync"
	"sync/atomic"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/store"
)

var (
	ErrSleepBusy       = errors.New("sleep cycle already in progress")
	ErrSleepRebuilding = errors.New("memory service is rebuilding embeddings")
	errSleepBusy       = ErrSleepBusy
	errSleepRebuilding = ErrSleepRebuilding
)

// SleepBusyError reports that another sleep cycle or preview is already active.
type SleepBusyError struct {
	RunID string
}

func (e *SleepBusyError) Error() string { return ErrSleepBusy.Error() }
func (e *SleepBusyError) Unwrap() error { return ErrSleepBusy }

// SleepStatus summarizes sleep consolidation runtime state and audit history.
type SleepStatus struct {
	Sleeping     bool               `json:"sleeping"`
	CurrentRunID string             `json:"currentRunId,omitempty"`
	LastRun      *store.SleepRun    `json:"lastRun,omitempty"`
	NextRunDate  string             `json:"nextRunDate"`
	Settings     config.SleepConfig `json:"settings"`
	ArchiveCount int                `json:"archiveCount"`
}

// ArchiveProposal describes one candidate archival produced by a dry-run preview.
type ArchiveProposal struct {
	ID         string `json:"id"`
	Content    string `json:"content"`
	Reason     string `json:"reason"`
	MergedInto string `json:"mergedInto,omitempty"`
}

// SynthesisProposal describes one candidate merged memory produced by a dry-run preview.
type SynthesisProposal struct {
	Content    string   `json:"content"`
	Durability string   `json:"durability"`
	SourceIDs  []string `json:"sourceIds"`
}

// SleepPreviewReport holds the full dry-run output of PreviewSleepCycle.
type SleepPreviewReport struct {
	ArchiveProposed   []ArchiveProposal   `json:"archiveProposed"`
	SynthesisProposed []SynthesisProposal `json:"synthesisProposed"`
	Examined          int                 `json:"examined"`
	InputTokens       int                 `json:"inputTokens"`
	OutputTokens      int                 `json:"outputTokens"`
	Skipped           string              `json:"skipped,omitempty"`
}

// sleepToken isolates cancellation and completion state per run so a late
// context.AfterFunc callback from a completed run can never abort a subsequent run.
type sleepToken struct {
	aborted  atomic.Bool
	cancel   context.CancelFunc
	done     chan struct{}
	final    *store.SleepRun
	finalErr error
}

func (t *sleepToken) abort() {
	if t == nil {
		return
	}
	t.aborted.Store(true)
	if t.cancel != nil {
		t.cancel()
	}
}

func (t *sleepToken) isAborted() bool {
	return t != nil && t.aborted.Load()
}

type sleepState struct {
	mu           sync.Mutex
	active       *sleepToken
	currentRunID string
	nowFn        func() time.Time
}

type sleepRunCtx struct {
	runID           string
	dry             bool
	tok             *sleepToken
	settings        config.SleepConfig
	examined        int
	exact           int
	expired         int
	simMerged       int
	llmMerged       int
	inTokens        int
	outTokens       int
	previewN        int
	dryArchived     map[string]bool
	storeLangLoaded bool
	storeLang       string
	proposals       []ArchiveProposal
	synths          []SynthesisProposal
}

func (s *Service) sleepNow() time.Time {
	if s.sleep.nowFn != nil {
		return s.sleep.nowFn()
	}
	return time.Now()
}

func (s *Service) sleepSettings() config.SleepConfig {
	if cfg := s.currentConfig(); cfg != nil {
		return cfg.Memory.Sleep
	}
	return config.Default("").Memory.Sleep
}

func (s *Service) isSleeping() bool {
	s.sleep.mu.Lock()
	defer s.sleep.mu.Unlock()
	return s.sleep.active != nil
}

// CancelSleep requests cancellation of the currently active sleep cycle or preview.
func (s *Service) CancelSleep() {
	s.sleep.mu.Lock()
	tok := s.sleep.active
	s.sleep.mu.Unlock()
	tok.abort()
}

func (s *Service) beginSleep(ctx context.Context) (context.Context, *sleepToken, string, error) {
	s.jobMu.Lock()
	defer s.jobMu.Unlock()
	if s.isRebuilding() {
		return nil, nil, "", errSleepRebuilding
	}
	s.sleep.mu.Lock()
	defer s.sleep.mu.Unlock()
	if s.sleep.active != nil {
		return nil, nil, s.sleep.currentRunID, errSleepBusy
	}
	runCtx, cancel := context.WithCancel(ctx)
	tok := &sleepToken{cancel: cancel, done: make(chan struct{})}
	s.sleep.active = tok
	s.sleep.currentRunID = ""
	return runCtx, tok, "", nil
}

func (s *Service) endSleep(tok *sleepToken) {
	if tok != nil && tok.cancel != nil {
		tok.cancel()
	}
	s.sleep.mu.Lock()
	if s.sleep.active == tok {
		s.sleep.active = nil
		s.sleep.currentRunID = ""
	}
	s.sleep.mu.Unlock()
}

// SleepStatus returns current consolidation state, latest run, next scheduled date, and archive count.
func (s *Service) SleepStatus(ctx context.Context) (*SleepStatus, error) {
	settings := s.sleepSettings()
	s.sleep.mu.Lock()
	sleeping := s.sleep.active != nil
	currentID := s.sleep.currentRunID
	s.sleep.mu.Unlock()

	runs, err := s.DB.ListSleepRuns(ctx, 5)
	if err != nil {
		return nil, err
	}
	var last *store.SleepRun
	if len(runs) > 0 {
		r := runs[0]
		last = &r
	}
	archiveCnt, err := s.DB.CountArchive(ctx)
	if err != nil {
		return nil, err
	}

	h, m, _ := parseDailyTime(settings.DailyTime)
	now := s.sleepNow().Local()
	today := localDateKey(now)
	nextDate := localDateKey(now.AddDate(0, 0, 1))
	if !completedSleepOn(runs, today) && now.Hour()*60+now.Minute() < h*60+m {
		nextDate = today
	}
	return &SleepStatus{
		Sleeping:     sleeping,
		CurrentRunID: currentID,
		LastRun:      last,
		NextRunDate:  nextDate,
		Settings:     settings,
		ArchiveCount: archiveCnt,
	}, nil
}

// StartSleepCycle synchronously acquires mutual-exclusion locks, persists the initial
// "running" row in memory_sleep_runs, and launches the 3-layer consolidation cycle in
// the background tied to Service.bgCtx (decoupled from HTTP request disconnects).
func (s *Service) StartSleepCycle(trigger string) (*store.SleepRun, error) {
	initial, _, err := s.startSleepCycle(trigger)
	return initial, err
}

func (s *Service) startSleepCycle(trigger string) (*store.SleepRun, *sleepToken, error) {
	if !s.startBg() {
		return nil, nil, ErrServiceClosed
	}
	if trigger == "" {
		trigger = "manual"
	}

	runCtx, tok, activeRunID, err := s.beginSleep(s.bgCtx)
	if err != nil {
		s.bgWG.Done()
		if errors.Is(err, ErrSleepBusy) {
			return nil, nil, &SleepBusyError{RunID: activeRunID}
		}
		return nil, nil, err
	}

	runID := store.GenerateID()
	startedAt := FormatISO(s.sleepNow())
	if err := s.DB.CreateSleepRun(runCtx, runID, trigger, startedAt); err != nil {
		s.endSleep(tok)
		close(tok.done)
		s.bgWG.Done()
		return nil, nil, err
	}
	s.sleep.mu.Lock()
	if s.sleep.active == tok {
		s.sleep.currentRunID = runID
	}
	s.sleep.mu.Unlock()

	initial := &store.SleepRun{
		ID:        runID,
		StartedAt: startedAt,
		Status:    "running",
		Trigger:   trigger,
	}
	go s.executeSleepRun(runCtx, tok, runID, trigger, startedAt)
	return initial, tok, nil
}

func (s *Service) executeSleepRun(runCtx context.Context, tok *sleepToken, runID, trigger, startedAt string) {
	defer s.bgWG.Done()
	defer close(tok.done)
	defer s.endSleep(tok)

	rc := &sleepRunCtx{
		runID:    runID,
		dry:      false,
		tok:      tok,
		settings: s.sleepSettings(),
	}
	runErr := s.runSleepLayers(runCtx, rc)

	final := store.SleepRun{
		ID:                 runID,
		StartedAt:          startedAt,
		EndedAt:            FormatISO(s.sleepNow()),
		Status:             "completed",
		Trigger:            trigger,
		Examined:           rc.examined,
		ArchivedExact:      rc.exact,
		ArchivedExpired:    rc.expired,
		ArchivedSimilarity: rc.simMerged,
		ArchivedLLM:        rc.llmMerged,
		InputTokens:        rc.inTokens,
		OutputTokens:       rc.outTokens,
	}
	switch {
	case errors.Is(runErr, errSleepCancelled) || errors.Is(runErr, context.Canceled) || tok.isAborted():
		final.Status = "cancelled"
	case runErr != nil:
		final.Status = "failed"
		final.Error = runErr.Error()
	}
	if uerr := s.DB.FinishSleepRun(context.Background(), final); uerr != nil {
		log.Printf("[MemorySleep] finish sleep run %s failed: %v", runID, uerr)
		tok.finalErr = uerr
		return
	}
	tok.final = &final
}

// RunSleepCycle executes the 3-layer consolidation cycle synchronously (for --direct CLI
// and scheduled runs), returning an existing active "running" row if already running.
func (s *Service) RunSleepCycle(ctx context.Context, trigger string) (*store.SleepRun, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	_, tok, err := s.startSleepCycle(trigger)
	if err != nil {
		var busy *SleepBusyError
		if errors.As(err, &busy) && busy.RunID != "" {
			if cur, gerr := s.DB.GetSleepRun(ctx, busy.RunID); gerr == nil && cur.Status == "running" {
				return cur, nil
			}
		}
		return nil, err
	}
	// Cancel only this run's token if caller ctx cancels; never affect a future run.
	stopLink := context.AfterFunc(ctx, func() { tok.abort() })
	defer stopLink()

	<-tok.done
	if tok.finalErr != nil {
		return nil, tok.finalErr
	}
	return tok.final, nil
}

// PreviewSleepCycle executes all 3 consolidation layers in read-only dry-run mode
// without mutating memories, vectors, archive, or sleep run history.
func (s *Service) PreviewSleepCycle(ctx context.Context) (*SleepPreviewReport, error) {
	if !s.startBg() {
		return nil, ErrServiceClosed
	}
	defer s.bgWG.Done()

	settings := s.sleepSettings()
	if !settings.Enabled {
		return &SleepPreviewReport{
			ArchiveProposed:   []ArchiveProposal{},
			SynthesisProposed: []SynthesisProposal{},
			Skipped:           "sleep consolidation is disabled in config",
		}, nil
	}
	runCtx, tok, _, err := s.beginSleep(s.bgCtx)
	if err != nil {
		if errors.Is(err, errSleepBusy) {
			return &SleepPreviewReport{
				ArchiveProposed:   []ArchiveProposal{},
				SynthesisProposed: []SynthesisProposal{},
				Skipped:           "a sleep cycle is currently running; preview deferred",
			}, nil
		}
		return nil, err
	}
	defer s.endSleep(tok)

	stopLink := context.AfterFunc(ctx, func() { tok.abort() })
	defer stopLink()

	rc := &sleepRunCtx{
		runID:       "preview",
		dry:         true,
		tok:         tok,
		settings:    settings,
		dryArchived: map[string]bool{},
		proposals:   []ArchiveProposal{},
		synths:      []SynthesisProposal{},
	}
	runErr := s.runSleepLayers(runCtx, rc)
	skipped := ""
	switch {
	case errors.Is(runErr, errSleepCancelled) || errors.Is(runErr, context.Canceled) || tok.isAborted():
		skipped = "cancelled"
	case runErr != nil:
		skipped = "preview failed: " + runErr.Error()
	}
	return &SleepPreviewReport{
		ArchiveProposed:   rc.proposals,
		SynthesisProposed: rc.synths,
		Examined:          rc.examined,
		InputTokens:       rc.inTokens,
		OutputTokens:      rc.outTokens,
		Skipped:           skipped,
	}, nil
}

// RunSleepScheduler heals interrupted runs on startup and checks once per minute
// to trigger the daily scheduled consolidation run with 3-failure daily backoff.
func (s *Service) RunSleepScheduler(ctx context.Context) {
	if !s.startBg() {
		return
	}
	defer s.bgWG.Done()

	if healed, err := s.DB.HealInterruptedSleepRuns(ctx); err != nil {
		log.Printf("[MemorySleep] heal interrupted runs failed: %v", err)
	} else if healed > 0 {
		log.Printf("[MemorySleep] marked %d interrupted run(s) as failed", healed)
	}

	wait := 5 * time.Second
	for {
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-s.bgCtx.Done():
			timer.Stop()
			return
		case <-timer.C:
		}
		wait = time.Minute
		s.sleepSchedulerTick(ctx)
	}
}

func (s *Service) sleepSchedulerTick(ctx context.Context) {
	if s.isSleeping() || s.isRebuilding() || s.isClosed() {
		return
	}
	settings := s.sleepSettings()
	if !settings.Enabled {
		return
	}
	h, m, _ := parseDailyTime(settings.DailyTime)
	now := s.sleepNow().Local()
	if now.Hour()*60+now.Minute() < h*60+m {
		return
	}
	today := localDateKey(now)
	recent, err := s.DB.ListSleepRuns(ctx, 10)
	if err != nil {
		log.Printf("[MemorySleep] scheduler list runs failed: %v", err)
		return
	}
	if completedSleepOn(recent, today) || shouldSleepBackOff(recent, today, sleepBackoffThreshold) {
		return
	}
	if _, err := s.RunSleepCycle(ctx, "scheduled"); err != nil {
		log.Printf("[MemorySleep] scheduled sleep cycle failed: %v", err)
	}
}
