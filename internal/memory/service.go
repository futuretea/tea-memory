package memory

import (
	"context"
	"errors"
	"strings"
	"sync"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/redact"
	"github.com/futuretea/tea-memory/internal/store"
)

// Embedder abstracts vector resolution and computation for Service.
type Embedder interface {
	Resolve() (*embeddings.Provider, error)
	Embed(ctx context.Context, text string) ([]float32, string, error)
	EmbedWith(ctx context.Context, p *embeddings.Provider, text string) ([]float32, error)
}

// Service owns core memory CRUD, semantic/lexical retrieval, backfill, rebuilds, and extraction.
type Service struct {
	DB            *store.DB
	Cfg           func() *config.Config
	Embedder      Embedder
	LLM           LLM
	RewriteBudget time.Duration

	cache         embedCache
	words         wordCache
	filler        vectorFiller
	jobMu         sync.Mutex // serializes rebuild vs sleep/preview start transitions (always acquired before rebuild.mu / sleep.mu)
	rebuild       rebuildState
	rewrite       rewriteBreaker
	sleep         sleepState
	extractHealth extractHealthState

	bgCtx     context.Context
	bgCancel  context.CancelFunc
	bgMu      sync.Mutex
	bgWG      sync.WaitGroup
	closed    bool
	closeOnce sync.Once
}

// ServiceStatus summarizes runtime readiness and embedding alignment.
type ServiceStatus struct {
	Ready                bool            `json:"ready"`
	Rebuilding           bool            `json:"rebuilding"`
	StoredEmbeddingModel string          `json:"storedEmbeddingModel,omitempty"`
	ActiveEmbeddingModel string          `json:"activeEmbeddingModel,omitempty"`
	NeedsRebuild         bool            `json:"needsRebuild"`
	Rebuild              RebuildProgress `json:"rebuild"`
	ExtractHealth        *ExtractHealth  `json:"extractHealth,omitempty"`
}

// CreateResult wraps a created memory plus vector storage status.
type CreateResult struct {
	Memory       *store.Memory `json:"memory"`
	VectorStored bool          `json:"vectorStored"`
	Warning      string        `json:"warning,omitempty"`
}

// RestoreResult wraps a restored memory and optional merged survivor reference.
type RestoreResult struct {
	Memory       *store.Memory `json:"memory"`
	MergedTarget *store.Memory `json:"mergedTarget,omitempty"`
	VectorStored bool          `json:"vectorStored"`
	Warning      string        `json:"warning,omitempty"`
}

// NewService constructs a Service backed by db, cfg, and embedder.
func NewService(db *store.DB, cfg func() *config.Config, embedder Embedder) *Service {
	bgCtx, bgCancel := context.WithCancel(context.Background())
	return &Service{
		DB:       db,
		Cfg:      cfg,
		Embedder: embedder,
		bgCtx:    bgCtx,
		bgCancel: bgCancel,
	}
}

// startBg registers a background task if the service has not started closing.
// Holding bgMu across the closed check and bgWG.Add prevents racing Close's bgWG.Wait.
func (s *Service) startBg() bool {
	s.bgMu.Lock()
	defer s.bgMu.Unlock()
	if s.closed {
		return false
	}
	s.bgWG.Add(1)
	return true
}

func (s *Service) isClosed() bool {
	s.bgMu.Lock()
	defer s.bgMu.Unlock()
	return s.closed
}

// Close cancels tracked background tasks (FillVectors, RebuildEmbeddings),
// waits for them to exit, and releases the caches and dedicated connection.
func (s *Service) Close() {
	if s == nil {
		return
	}
	s.closeOnce.Do(func() {
		s.bgMu.Lock()
		s.closed = true
		s.bgMu.Unlock()
		s.CancelRebuild()
		s.CancelSleep()
		if s.bgCancel != nil {
			s.bgCancel()
		}
		s.bgWG.Wait()
		s.cache.close()
		s.words.mu.Lock()
		s.words.rows, s.words.postings = nil, nil
		s.words.mu.Unlock()
	})
}

func (s *Service) currentConfig() *config.Config {
	if s == nil || s.Cfg == nil {
		return nil
	}
	return s.Cfg()
}

// Create persists a memory; content is redacted before embedding and storage.
// If embedding fails or is unconfigured, text is still kept.
func (s *Service) Create(ctx context.Context, in store.CreateInput) (*CreateResult, error) {
	safeContent := strings.TrimSpace(redact.Text(in.Content))
	if safeContent == "" {
		return nil, errors.New("content is required")
	}
	in.Content = safeContent

	var vec []float32
	var modelLabel, warning string
	if s.Embedder != nil {
		v, ml, err := s.Embedder.Embed(ctx, safeContent)
		switch {
		case err == nil:
			vec, modelLabel = v, ml
		case errors.Is(err, embeddings.ErrNoProvider):
			warning = "no embedding model configured; stored without vector"
		case errors.Is(err, embeddings.ErrModelNotDownloaded):
			warning = err.Error() + "; stored without vector (run `tea-memory models download`)"
		default:
			warning = "embedding failed (" + err.Error() + "); stored without vector"
		}
	} else {
		warning = "no embedding model configured; stored without vector"
	}
	m, err := s.DB.CreateMemory(ctx, in, vec)
	if err != nil {
		return nil, err
	}
	if len(vec) > 0 {
		s.cache.invalidate()
		if stored, ok, _ := s.DB.GetMeta(ctx, "embedding_model"); !ok || stored == "" {
			_ = s.DB.SetMeta(ctx, "embedding_model", modelLabel)
		}
	}
	return &CreateResult{Memory: m, VectorStored: len(vec) > 0, Warning: warning}, nil
}

// Get retrieves one memory by id.
func (s *Service) Get(ctx context.Context, id string) (*store.Memory, error) {
	return s.DB.GetMemory(ctx, id)
}

// List returns paginated memories and total count.
func (s *Service) List(ctx context.Context, f store.ListFilter) ([]store.Memory, int, error) {
	items, err := s.DB.ListMemories(ctx, f)
	if err != nil {
		return nil, 0, err
	}
	total, err := s.DB.CountMemories(ctx, f)
	if err != nil {
		return nil, 0, err
	}
	return items, total, nil
}

// Update modifies content/metadata (redacting before embedding) and recomputes or drops stale vectors.
func (s *Service) Update(ctx context.Context, id string, in store.UpdateInput) (*store.Memory, error) {
	existing, err := s.DB.GetMemory(ctx, id)
	if err != nil {
		return nil, err
	}
	newContent := existing.Content
	contentChanged := false
	if in.Content != nil {
		safe := strings.TrimSpace(redact.Text(*in.Content))
		if safe != "" && safe != existing.Content {
			newContent = safe
			in.Content = &safe
			contentChanged = true
		}
	}
	var vec []float32
	dropVec := false
	if contentChanged {
		if s.Embedder != nil {
			if v, _, err := s.Embedder.Embed(ctx, newContent); err == nil {
				vec = v
			} else {
				dropVec = true
			}
		} else {
			dropVec = true
		}
	}
	m, err := s.DB.UpdateMemory(ctx, id, in, vec, dropVec)
	if err != nil {
		return nil, err
	}
	if len(vec) > 0 || dropVec {
		s.cache.invalidate()
	}
	return m, nil
}

// Delete removes one memory and its vector.
func (s *Service) Delete(ctx context.Context, id string) error {
	if err := s.DB.DeleteMemory(ctx, id); err != nil {
		return err
	}
	s.cache.invalidate()
	return nil
}

// Clear removes all memories matching filter.
func (s *Service) Clear(ctx context.Context, f store.ListFilter) (int64, error) {
	n, err := s.DB.ClearMemories(ctx, f)
	if err != nil {
		return 0, err
	}
	s.cache.invalidate()
	return n, nil
}

// Stats returns aggregate store statistics.
func (s *Service) Stats(ctx context.Context) (*store.Stats, error) {
	return s.DB.GetStats(ctx)
}

// ListArchive returns soft-deleted archive rows.
func (s *Service) ListArchive(ctx context.Context, runID string, limit, offset int) ([]store.ArchiveEntry, int, error) {
	return s.DB.ListArchive(ctx, runID, limit, offset)
}

// RestoreArchive restores an archived memory, recomputing its vector if possible.
func (s *Service) RestoreArchive(ctx context.Context, archiveID string) (*RestoreResult, error) {
	entry, err := s.DB.GetArchiveEntry(ctx, archiveID)
	if err != nil {
		return nil, err
	}
	safeContent := redact.Text(entry.Content)
	var vec []float32
	var warning string
	if s.Embedder != nil {
		if v, _, err := s.Embedder.Embed(ctx, safeContent); err == nil {
			vec = v
		} else if errors.Is(err, embeddings.ErrNoProvider) {
			warning = "no embedding model configured; restored without vector"
		} else {
			warning = "embedding failed (" + err.Error() + "); restored without vector"
		}
	} else {
		warning = "no embedding model configured; restored without vector"
	}
	restored, mergedTarget, err := s.DB.RestoreArchive(ctx, archiveID, vec)
	if err != nil {
		return nil, err
	}
	if len(vec) > 0 {
		s.cache.invalidate()
	}
	return &RestoreResult{
		Memory:       restored,
		MergedTarget: mergedTarget,
		VectorStored: len(vec) > 0,
		Warning:      warning,
	}, nil
}

// ListSleepRuns returns sleep run audit rows.
func (s *Service) ListSleepRuns(ctx context.Context, limit int) ([]store.SleepRun, error) {
	return s.DB.ListSleepRuns(ctx, limit)
}

// Status reports readiness, stored/active embedding model, and rebuild status.
func (s *Service) Status(ctx context.Context) (*ServiceStatus, error) {
	stored, _, err := s.DB.GetMeta(ctx, "embedding_model")
	if err != nil {
		return nil, err
	}
	active := ""
	if s.Embedder != nil {
		if p, err := s.Embedder.Resolve(); err == nil && p != nil {
			active = p.Type + ":" + p.Model
		}
	}
	total, err := s.DB.CountMemories(ctx, store.ListFilter{})
	if err != nil {
		return nil, err
	}
	rb := s.RebuildProgress()
	rebuilding := rb.Status == "rebuilding"
	activeLLM := ""
	if s.LLM != nil {
		activeLLM = s.LLM.ConfiguredModel()
	}
	return &ServiceStatus{
		Ready:                !rebuilding,
		Rebuilding:           rebuilding,
		StoredEmbeddingModel: stored,
		ActiveEmbeddingModel: active,
		NeedsRebuild:         total > 0 && active != "" && stored != active,
		Rebuild:              rb,
		ExtractHealth:        s.extractHealth.snapshot(activeLLM),
	}, nil
}
