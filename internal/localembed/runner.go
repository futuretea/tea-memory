package localembed

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net/http"
	"os"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"github.com/futuretea/tea-memory/internal/embedrun"
)

const (
	defaultIdleTTL     = 3 * time.Minute
	maxLoadedModels    = 2
	maxCachedVectors   = 64
	defaultModelHost   = "https://huggingface.co/"
	defaultStallPeriod = 60 * time.Second
)

// ErrModelNotDownloaded signals that the requested local model is not yet cached on disk.
var ErrModelNotDownloaded = errors.New("local embedding model is not downloaded")

// DownloadProgress reports the latest local model download state.
type DownloadProgress struct {
	Status      string  `json:"status"` // idle | downloading | ready | error
	ModelID     string  `json:"modelId,omitempty"`
	File        string  `json:"file,omitempty"`
	Progress    float64 `json:"progress"`
	LoadedBytes int64   `json:"loadedBytes,omitempty"`
	TotalBytes  int64   `json:"totalBytes,omitempty"`
	Error       string  `json:"error,omitempty"`
}

// Runner manages local ONNX model downloads, residency, idle eviction, and vector caching.
type Runner struct {
	CacheDir    string
	ModelHost   string
	HTTPClient  *http.Client
	IdleTTL     time.Duration
	StallPeriod time.Duration
	Now         func() time.Time
	LoadFn      func(dir string) (*embedrun.Model, error)

	mu     sync.Mutex
	loadMu sync.Mutex
	loaded map[string]*loadedModel
	dls    map[string]*inFlightDownload
	prog   DownloadProgress
	armed  bool
}

type loadedModel struct {
	m     *embedrun.Model
	last  time.Time
	runMu sync.Mutex
	cache *vecLRU
}

type inFlightDownload struct {
	done   chan struct{}
	cancel context.CancelFunc
	err    error
}

type vecLRU struct {
	mu    sync.Mutex
	by    map[[sha256.Size]byte][]float32
	order [][sha256.Size]byte
}

func newVecLRU() *vecLRU {
	return &vecLRU{by: map[[sha256.Size]byte][]float32{}}
}

func (c *vecLRU) get(k [sha256.Size]byte) []float32 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if v, ok := c.by[k]; ok {
		return slices.Clone(v)
	}
	return nil
}

func (c *vecLRU) put(k [sha256.Size]byte, v []float32) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.by[k]; !exists {
		if len(c.order) >= maxCachedVectors {
			delete(c.by, c.order[0])
			c.order = slices.Delete(c.order, 0, 1)
		}
		c.order = append(c.order, k)
	}
	c.by[k] = slices.Clone(v)
}

// NewRunner creates a Runner storing models in cacheDir.
func NewRunner(cacheDir string) *Runner {
	return &Runner{
		CacheDir:    cacheDir,
		ModelHost:   defaultModelHost,
		IdleTTL:     defaultIdleTTL,
		StallPeriod: defaultStallPeriod,
		loaded:      map[string]*loadedModel{},
		dls:         map[string]*inFlightDownload{},
		prog:        DownloadProgress{Status: "idle"},
	}
}

func (r *Runner) now() time.Time {
	if r.Now != nil {
		return r.Now()
	}
	return time.Now()
}

func (r *Runner) idle() time.Duration {
	if r.IdleTTL > 0 {
		return r.IdleTTL
	}
	return defaultIdleTTL
}

// Close cancels all in-flight downloads and releases loaded models.
func (r *Runner) Close() {
	r.mu.Lock()
	var cancels []context.CancelFunc
	var dones []chan struct{}
	for _, dl := range r.dls {
		if dl.cancel != nil {
			cancels = append(cancels, dl.cancel)
		}
		dones = append(dones, dl.done)
	}
	r.loaded = map[string]*loadedModel{}
	r.mu.Unlock()

	for _, c := range cancels {
		c()
	}
	for _, ch := range dones {
		<-ch
	}
	debug.FreeOSMemory()
}

// ListModels returns catalog models annotated with download state.
func (r *Runner) ListModels() []ModelInfo {
	out := make([]ModelInfo, len(Catalog))
	for i, m := range Catalog {
		m.Downloaded = IsDownloaded(r.CacheDir, m)
		out[i] = m
	}
	return out
}

// Progress returns the latest download progress snapshot.
func (r *Runner) Progress() DownloadProgress {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.prog.Status == "" {
		return DownloadProgress{Status: "idle"}
	}
	return r.prog
}

// Embed computes a normalized float32 embedding for text using the given local model ID.
func (r *Runner) Embed(ctx context.Context, modelID, text string, autoDownload bool) ([]float32, error) {
	m, ok := Resolve(modelID)
	if !ok {
		return nil, fmt.Errorf("unknown local embedding model %q", modelID)
	}
	if !IsDownloaded(r.CacheDir, m) {
		if !autoDownload {
			return nil, fmt.Errorf("%w: %s", ErrModelNotDownloaded, m.ID)
		}
		if err := r.Download(ctx, m.ID); err != nil {
			return nil, err
		}
	}
	lm, err := r.getOrLoad(m)
	if err != nil {
		return nil, err
	}
	key := sha256.Sum256([]byte(text))
	if cached := lm.cache.get(key); cached != nil {
		r.touch(m.HuggingfaceID)
		return cached, nil
	}
	lm.runMu.Lock()
	defer lm.runMu.Unlock()
	if cached := lm.cache.get(key); cached != nil {
		r.touch(m.HuggingfaceID)
		return cached, nil
	}
	vec, err := lm.m.EmbedContext(ctx, text)
	if err != nil {
		return nil, err
	}
	lm.cache.put(key, vec)
	r.touch(m.HuggingfaceID)
	return vec, nil
}

// DeleteModel cancels any in-flight download, unloads the resident model, and
// safely removes its cache directory after refusing symlinks.
func (r *Runner) DeleteModel(modelID string) error {
	m, ok := Resolve(modelID)
	if !ok {
		return fmt.Errorf("unknown local embedding model %q", modelID)
	}
	r.mu.Lock()
	dl := r.dls[m.HuggingfaceID]
	r.mu.Unlock()
	if dl != nil {
		if dl.cancel != nil {
			dl.cancel()
		}
		<-dl.done
	}

	r.loadMu.Lock()
	defer r.loadMu.Unlock()
	r.Release(m.HuggingfaceID)
	dir, err := ModelDir(r.CacheDir, m)
	if err != nil {
		return err
	}
	if err := os.RemoveAll(dir); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// Release evicts a loaded model from memory.
func (r *Runner) Release(hfID string) {
	r.mu.Lock()
	if r.loaded != nil {
		delete(r.loaded, hfID)
	}
	r.mu.Unlock()
	debug.FreeOSMemory()
}

func (r *Runner) getOrLoad(m ModelInfo) (*loadedModel, error) {
	r.mu.Lock()
	if r.loaded == nil {
		r.loaded = map[string]*loadedModel{}
	}
	if lm := r.loaded[m.HuggingfaceID]; lm != nil {
		lm.last = r.now()
		r.mu.Unlock()
		return lm, nil
	}
	r.mu.Unlock()

	r.loadMu.Lock()
	defer r.loadMu.Unlock()
	r.mu.Lock()
	if lm := r.loaded[m.HuggingfaceID]; lm != nil {
		lm.last = r.now()
		r.mu.Unlock()
		return lm, nil
	}
	r.mu.Unlock()

	dir, err := ModelDir(r.CacheDir, m)
	if err != nil {
		return nil, err
	}
	loader := r.LoadFn
	if loader == nil {
		loader = embedrun.Load
	}
	model, err := loader(dir)
	if err != nil {
		return nil, err
	}
	lm := &loadedModel{m: model, last: r.now(), cache: newVecLRU()}

	r.mu.Lock()
	r.evictOverflowLocked()
	r.loaded[m.HuggingfaceID] = lm
	r.armSweepLocked()
	r.mu.Unlock()
	return lm, nil
}

func (r *Runner) evictOverflowLocked() {
	for len(r.loaded) >= maxLoadedModels {
		var oldestKey string
		var oldestTime time.Time
		for k, v := range r.loaded {
			if oldestKey == "" || v.last.Before(oldestTime) {
				oldestKey, oldestTime = k, v.last
			}
		}
		if oldestKey == "" {
			break
		}
		delete(r.loaded, oldestKey)
	}
}

func (r *Runner) touch(hfID string) {
	r.mu.Lock()
	if lm := r.loaded[hfID]; lm != nil {
		lm.last = r.now()
	}
	r.armSweepLocked()
	r.mu.Unlock()
}

func (r *Runner) armSweepLocked() {
	if r.armed || len(r.loaded) == 0 {
		return
	}
	r.armed = true
	ttl := r.idle()
	time.AfterFunc(ttl, r.sweep)
}

func (r *Runner) sweep() {
	r.mu.Lock()
	r.armed = false
	cutoff := r.now().Add(-r.idle())
	evicted := false
	for k, v := range r.loaded {
		if v.last.Before(cutoff) {
			delete(r.loaded, k)
			evicted = true
		}
	}
	if len(r.loaded) > 0 {
		r.armSweepLocked()
	}
	r.mu.Unlock()
	if evicted {
		debug.FreeOSMemory()
	}
}
