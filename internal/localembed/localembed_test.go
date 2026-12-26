package localembed

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDownloadListAndDeleteModel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("mock-artifact:" + r.URL.Path))
	}))
	defer srv.Close()

	cacheDir := t.TempDir()
	runner := NewRunner(cacheDir)
	runner.ModelHost = srv.URL + "/"
	runner.HTTPClient = srv.Client()

	m, ok := Resolve("all-MiniLM-L6-v2")
	if !ok {
		t.Fatal("expected default model in catalog")
	}
	if IsDownloaded(cacheDir, m) {
		t.Fatal("expected not downloaded initially")
	}

	if err := runner.Download(context.Background(), m.ID); err != nil {
		t.Fatalf("Download failed: %v", err)
	}
	if !IsDownloaded(cacheDir, m) {
		t.Fatal("expected model downloaded after Download()")
	}
	if p := runner.Progress(); p.Status != "ready" || p.Progress != 100 {
		t.Fatalf("unexpected progress: %+v", p)
	}

	list := runner.ListModels()
	if len(list) == 0 || !list[0].Downloaded {
		t.Fatalf("expected catalog[0] downloaded, got %+v", list)
	}

	if err := runner.DeleteModel(m.ID); err != nil {
		t.Fatalf("DeleteModel failed: %v", err)
	}
	if IsDownloaded(cacheDir, m) {
		t.Fatal("expected model removed after DeleteModel")
	}
}

func TestDownloadFailureAndStallCleanup(t *testing.T) {
	blockCh := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "config.json") {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("partial"))
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			select {
			case <-blockCh:
			case <-r.Context().Done():
			}
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer func() {
		close(blockCh)
		srv.Close()
	}()

	cacheDir := t.TempDir()
	runner := NewRunner(cacheDir)
	runner.ModelHost = srv.URL + "/"
	runner.HTTPClient = srv.Client()
	runner.StallPeriod = 80 * time.Millisecond

	err := runner.Download(context.Background(), DefaultModelID)
	if err == nil || !errors.Is(err, errStalled) {
		t.Fatalf("expected errStalled, got %v", err)
	}
	m, _ := Resolve(DefaultModelID)
	if IsDownloaded(cacheDir, m) {
		t.Fatal("stalled download must not mark model downloaded")
	}
	dir, _ := ModelDir(cacheDir, m)
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if filepath.Ext(e.Name()) == ".tmp" {
			t.Fatalf("leftover tmp file after stall: %s", e.Name())
		}
	}
}

func TestRefusesSymlinksInModelPath(t *testing.T) {
	outside := t.TempDir()
	cacheDir := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(cacheDir, "Xenova")); err != nil {
		t.Skipf("symlink unsupported: %v", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok"))
	}))
	defer srv.Close()

	runner := NewRunner(cacheDir)
	runner.ModelHost = srv.URL + "/"
	runner.HTTPClient = srv.Client()

	if err := runner.Download(context.Background(), DefaultModelID); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected symlink refusal on Download, got %v", err)
	}
	if err := runner.DeleteModel(DefaultModelID); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected symlink refusal on DeleteModel, got %v", err)
	}
	// Ensure outside dir was never touched or removed.
	if _, err := os.Stat(outside); err != nil {
		t.Fatalf("outside directory was affected: %v", err)
	}
}
