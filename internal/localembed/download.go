package localembed

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"
)

var errStalled = errors.New("model download stalled")

func (r *Runner) host() string {
	h := strings.TrimSpace(r.ModelHost)
	if h == "" {
		h = defaultModelHost
	}
	if !strings.HasSuffix(h, "/") {
		h += "/"
	}
	return h
}

func (r *Runner) stallPeriod() time.Duration {
	if r.StallPeriod > 0 {
		return r.StallPeriod
	}
	return defaultStallPeriod
}

func (r *Runner) client() *http.Client {
	if r.HTTPClient != nil {
		return r.HTTPClient
	}
	return &http.Client{Timeout: 0}
}

// Download fetches all required files for modelID atomically into CacheDir.
func (r *Runner) Download(ctx context.Context, modelID string) error {
	m, ok := Resolve(modelID)
	if !ok {
		return fmt.Errorf("unknown local embedding model %q", modelID)
	}
	if IsDownloaded(r.CacheDir, m) {
		return nil
	}
	r.mu.Lock()
	if r.dls == nil {
		r.dls = map[string]*inFlightDownload{}
	}
	if existing := r.dls[m.HuggingfaceID]; existing != nil {
		r.mu.Unlock()
		select {
		case <-existing.done:
			return existing.err
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	dlCtx, cancel := context.WithCancel(ctx)
	dl := &inFlightDownload{done: make(chan struct{}), cancel: cancel}
	r.dls[m.HuggingfaceID] = dl
	r.prog = DownloadProgress{Status: "downloading", ModelID: m.ID, Progress: 0}
	r.mu.Unlock()

	err := r.fetchModelFiles(dlCtx, m)
	cancel()

	r.mu.Lock()
	dl.err = err
	close(dl.done)
	delete(r.dls, m.HuggingfaceID)
	if err != nil {
		r.prog = DownloadProgress{Status: "error", ModelID: m.ID, Error: err.Error()}
	} else {
		r.prog = DownloadProgress{Status: "ready", ModelID: m.ID, Progress: 100}
	}
	r.mu.Unlock()
	return err
}

func (r *Runner) fetchModelFiles(ctx context.Context, m ModelInfo) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	dir, err := ModelDir(r.CacheDir, m)
	if err != nil {
		return err
	}
	base, err := filepath.Abs(r.CacheDir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if err := refuseSymlinks(base, dir); err != nil {
		return err
	}
	for idx, rel := range modelFiles {
		dest := filepath.Join(dir, filepath.FromSlash(rel))
		if err := refuseSymlinks(base, dest); err != nil {
			return err
		}
		if st, err := os.Lstat(dest); err == nil && st.Mode().IsRegular() {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(dest), 0o700); err != nil {
			return err
		}
		if err := refuseSymlinks(base, dest); err != nil {
			return err
		}
		url := r.host() + m.HuggingfaceID + "/resolve/main/" + rel
		if err := r.downloadFile(ctx, base, m.ID, rel, idx, len(modelFiles), url, dest); err != nil {
			return err
		}
	}
	return nil
}

func (r *Runner) downloadFile(ctx context.Context, base, modelID, rel string, idx, totalFiles int, url, dest string) error {
	reqCtx, cancelReq := context.WithCancel(ctx)
	defer cancelReq()

	stall := r.stallPeriod()
	var stalled atomic.Bool
	timer := time.AfterFunc(stall, func() {
		stalled.Store(true)
		cancelReq()
	})
	defer timer.Stop()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := r.client().Do(req)
	if err != nil {
		if stalled.Load() {
			return fmt.Errorf("download %s: %w", rel, errStalled)
		}
		return fmt.Errorf("download %s: %w", rel, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download %s: HTTP %d", rel, resp.StatusCode)
	}

	tmp, err := os.CreateTemp(filepath.Dir(dest), ".download-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		_ = tmp.Close()
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	var loaded int64
	buf := make([]byte, 32*1024)
	for {
		timer.Reset(stall)
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := tmp.Write(buf[:n]); werr != nil {
				return werr
			}
			loaded += int64(n)
			r.updateProgress(modelID, rel, idx, totalFiles, loaded, resp.ContentLength)
		}
		if errors.Is(rerr, io.EOF) {
			break
		}
		if rerr != nil {
			if stalled.Load() {
				return fmt.Errorf("download %s: %w", rel, errStalled)
			}
			return rerr
		}
	}
	timer.Stop()
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpPath, 0o600); err != nil {
		return err
	}
	if err := refuseSymlinks(base, dest); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, dest); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (r *Runner) updateProgress(modelID, file string, idx, totalFiles int, loaded, total int64) {
	fileFrac := 0.0
	if total > 0 {
		fileFrac = min(1, float64(loaded)/float64(total))
	}
	overall := (float64(idx) + fileFrac) / float64(totalFiles) * 100
	r.mu.Lock()
	r.prog = DownloadProgress{
		Status:      "downloading",
		ModelID:     modelID,
		File:        file,
		Progress:    overall,
		LoadedBytes: loaded,
		TotalBytes:  total,
	}
	r.mu.Unlock()
}
