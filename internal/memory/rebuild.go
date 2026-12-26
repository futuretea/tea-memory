package memory

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/store"
)

const rebuildConcurrency = 10

var (
	// ErrServiceClosed reports that Service.Close has started or completed.
	ErrServiceClosed = errors.New("memory service is closed")
	// ErrRebuildBusy reports that an embedding rebuild is already running.
	ErrRebuildBusy = errors.New("rebuild already in progress")
)

// RebuildProgress describes the current state of an embedding rebuild job.
type RebuildProgress struct {
	JobID   string `json:"jobId,omitempty"`
	Status  string `json:"status"` // idle | rebuilding | completed | error | cancelled
	Total   int    `json:"total"`
	Current int    `json:"current"`
	Error   string `json:"error,omitempty"`
}

// rebuildJob isolates cancellation and completion state per rebuild run so
// cancelling one caller context never aborts a subsequent rebuild.
type rebuildJob struct {
	id        string
	cancelled atomic.Bool
	cancel    context.CancelFunc
	done      chan struct{}
	err       error
}

func (j *rebuildJob) abort() {
	if j == nil {
		return
	}
	j.cancelled.Store(true)
	if j.cancel != nil {
		j.cancel()
	}
}

func (j *rebuildJob) isAborted() bool {
	return j != nil && j.cancelled.Load()
}

type rebuildState struct {
	mu      sync.Mutex
	jobID   string
	status  string
	total   int
	current int
	errMsg  string
	active  *rebuildJob
}

func (r *rebuildState) snapshotLocked() RebuildProgress {
	st := r.status
	if st == "" {
		st = "idle"
	}
	return RebuildProgress{
		JobID:   r.jobID,
		Status:  st,
		Total:   r.total,
		Current: r.current,
		Error:   r.errMsg,
	}
}

func (r *rebuildState) snapshot() RebuildProgress {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.snapshotLocked()
}

func (r *rebuildState) running() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.status == "rebuilding"
}

// RebuildProgress returns the latest rebuild snapshot.
func (s *Service) RebuildProgress() RebuildProgress {
	return s.rebuild.snapshot()
}

// CancelRebuild aborts the currently active embedding rebuild, if any.
func (s *Service) CancelRebuild() {
	s.rebuild.mu.Lock()
	job := s.rebuild.active
	s.rebuild.mu.Unlock()
	job.abort()
}

func (s *Service) isRebuilding() bool {
	return s.rebuild.running()
}

// StartRebuild validates provider readiness, acquires mutual-exclusion locks
// synchronously, assigns a unique JobID, and launches the rebuild in the background
// tied to Service.bgCtx (decoupled from HTTP request disconnects).
func (s *Service) StartRebuild() (RebuildProgress, error) {
	_, prog, err := s.startRebuild()
	return prog, err
}

func (s *Service) startRebuild() (*rebuildJob, RebuildProgress, error) {
	if !s.startBg() {
		return nil, RebuildProgress{}, ErrServiceClosed
	}
	if s.Embedder == nil {
		s.bgWG.Done()
		return nil, RebuildProgress{}, embeddings.ErrNoProvider
	}
	p, err := s.Embedder.Resolve()
	if err != nil {
		s.bgWG.Done()
		return nil, RebuildProgress{}, err
	}

	s.jobMu.Lock()
	if s.isSleeping() {
		s.jobMu.Unlock()
		s.bgWG.Done()
		return nil, RebuildProgress{}, ErrSleepBusy
	}
	s.rebuild.mu.Lock()
	if s.rebuild.status == "rebuilding" {
		s.rebuild.mu.Unlock()
		s.jobMu.Unlock()
		s.bgWG.Done()
		return nil, RebuildProgress{}, ErrRebuildBusy
	}
	jobID := store.GenerateID()
	jobCtx, cancel := context.WithCancel(s.bgCtx)
	job := &rebuildJob{
		id:     jobID,
		cancel: cancel,
		done:   make(chan struct{}),
	}
	s.rebuild.jobID = jobID
	s.rebuild.status = "rebuilding"
	s.rebuild.total = 0
	s.rebuild.current = 0
	s.rebuild.errMsg = ""
	s.rebuild.active = job
	prog := s.rebuild.snapshotLocked()
	s.rebuild.mu.Unlock()
	s.jobMu.Unlock()

	go s.runRebuild(p, jobCtx, job)
	return job, prog, nil
}

// RebuildEmbeddings recomputes vectors for all stored memories synchronously using
// the currently resolved embedding provider and atomically swaps memory_embeddings.
// Any partial embedding failure aborts the swap so previous embeddings are never wiped.
func (s *Service) RebuildEmbeddings(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	job, _, err := s.startRebuild()
	if err != nil {
		return err
	}
	stopLink := context.AfterFunc(ctx, func() { job.abort() })
	defer stopLink()
	<-job.done
	return job.err
}

func (s *Service) runRebuild(p *embeddings.Provider, jobCtx context.Context, job *rebuildJob) {
	defer s.bgWG.Done()
	defer close(job.done)
	defer job.cancel()

	err := s.executeRebuild(p, jobCtx, job)
	job.err = s.finishRebuild(job, err)
}

func (s *Service) executeRebuild(p *embeddings.Provider, jobCtx context.Context, job *rebuildJob) error {
	rows, err := s.readWordRows(jobCtx, 0)
	if err != nil {
		return err
	}
	modelLabel := p.Type + ":" + p.Model
	if len(rows) == 0 {
		return s.DB.SetMeta(jobCtx, "embedding_model", modelLabel)
	}
	s.rebuild.mu.Lock()
	if s.rebuild.active == job {
		s.rebuild.total = len(rows)
	}
	s.rebuild.mu.Unlock()

	// Probe first memory to verify provider works and determine target dimensions.
	firstVec, err := s.Embedder.EmbedWith(jobCtx, p, rows[0].Content)
	if err != nil {
		return err
	}
	expectedContent := make(map[string]string, len(rows))
	for _, r := range rows {
		expectedContent[r.ID] = r.Content
	}
	vecs := make(map[string][]float32, len(rows))
	vecs[rows[0].ID] = firstVec
	s.setRebuildCurrent(job, 1)

	rest := rows[1:]
	done := 1
	var failedCount atomic.Int64
	var firstFailOnce sync.Once
	var firstFailErr error
	for i := 0; i < len(rest); i += rebuildConcurrency {
		if job.isAborted() || jobCtx.Err() != nil {
			if failedCount.Load() > 0 {
				break
			}
			return context.Canceled
		}
		batch := rest[i:min(i+rebuildConcurrency, len(rest))]
		batchOut := make([][]float32, len(batch))
		var wg sync.WaitGroup
		for j, row := range batch {
			wg.Add(1)
			go func(idx int, id, text string) {
				defer wg.Done()
				v, e := s.Embedder.EmbedWith(jobCtx, p, text)
				if e != nil {
					failedCount.Add(1)
					firstFailOnce.Do(func() { firstFailErr = e })
					job.cancel()
					return
				}
				if len(v) != len(firstVec) {
					dimErr := fmt.Errorf("inconsistent embedding dimension for %s: got %d want %d", id, len(v), len(firstVec))
					failedCount.Add(1)
					firstFailOnce.Do(func() { firstFailErr = dimErr })
					job.cancel()
					return
				}
				batchOut[idx] = v
			}(j, row.ID, row.Content)
		}
		wg.Wait()
		for j, v := range batchOut {
			if len(v) > 0 {
				vecs[batch[j].ID] = v
			}
			done++
			s.setRebuildCurrent(job, done)
		}
		if failedCount.Load() > 0 {
			break
		}
	}
	if n := failedCount.Load(); n > 0 {
		return fmt.Errorf("rebuild aborted: %d/%d embeddings failed (first error: %w); existing vectors preserved", n, len(rows), firstFailErr)
	}
	if job.isAborted() || jobCtx.Err() != nil {
		return context.Canceled
	}
	if err := s.DB.ReplaceAllEmbeddings(jobCtx, vecs, expectedContent, modelLabel); err != nil {
		return err
	}
	s.cache.invalidate()
	return nil
}

func (s *Service) setRebuildCurrent(job *rebuildJob, n int) {
	s.rebuild.mu.Lock()
	if s.rebuild.active == job {
		s.rebuild.current = n
	}
	s.rebuild.mu.Unlock()
}

func (s *Service) finishRebuild(job *rebuildJob, err error) error {
	if job.isAborted() && err == nil {
		err = context.Canceled
	}
	s.rebuild.mu.Lock()
	if s.rebuild.active == job {
		s.rebuild.active = nil
		switch {
		case err == nil:
			s.rebuild.status = "completed"
			s.rebuild.errMsg = ""
		case errors.Is(err, context.Canceled) || job.isAborted():
			s.rebuild.status = "cancelled"
			s.rebuild.errMsg = "rebuild cancelled"
			err = context.Canceled
		default:
			s.rebuild.status = "error"
			s.rebuild.errMsg = err.Error()
		}
	}
	s.rebuild.mu.Unlock()
	return err
}
