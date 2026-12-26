package daemon

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
)

const (
	maxBodyBytes = 4 << 20
	maxListLimit = 500
)

// Server exposes the loopback-only HTTP API for tea-memory.
type Server struct {
	Cfg        func() *config.Config
	Svc        *memory.Service
	Local      *localembed.Runner
	Token      string
	Version    string
	OnShutdown func()

	mu      sync.Mutex
	baseCtx context.Context
}

// GenerateToken returns a cryptographically random 32-byte hex bearer token.
func GenerateToken() (string, error) {
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf), nil
}

// Handler builds the authenticated HTTP mux.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", s.handleHealth)
	mux.HandleFunc("POST /api/shutdown", s.auth(s.handleShutdown))
	mux.HandleFunc("GET /api/config", s.auth(s.handleConfig))

	mux.HandleFunc("GET /api/memories/status", s.auth(s.handleStatus))
	mux.HandleFunc("GET /api/memories/stats", s.auth(s.handleStats))
	mux.HandleFunc("GET /api/memories/rebuild-progress", s.auth(s.handleRebuildProgress))
	mux.HandleFunc("POST /api/memories/rebuild", s.auth(s.handleRebuild))
	mux.HandleFunc("POST /api/memories/cancel-rebuild", s.auth(s.handleCancelRebuild))
	mux.HandleFunc("GET /api/memories/archive", s.auth(s.handleListArchive))
	mux.HandleFunc("POST /api/memories/archive/{id}/restore", s.auth(s.handleRestoreArchive))
	mux.HandleFunc("GET /api/memories/sleep/status", s.auth(s.handleSleepStatus))
	mux.HandleFunc("POST /api/memories/sleep/run", s.auth(s.handleSleepRun))
	mux.HandleFunc("POST /api/memories/sleep/preview", s.auth(s.handleSleepPreview))
	mux.HandleFunc("POST /api/memories/sleep/cancel", s.auth(s.handleSleepCancel))
	mux.HandleFunc("GET /api/memories/sleep/runs", s.auth(s.handleSleepRuns))
	mux.HandleFunc("POST /api/memories/search", s.auth(s.handleSearch))
	mux.HandleFunc("POST /api/memories/retrieve", s.auth(s.handleRetrieve))
	mux.HandleFunc("POST /api/memories/extract", s.auth(s.handleExtract))

	mux.HandleFunc("GET /api/memories", s.auth(s.handleList))
	mux.HandleFunc("POST /api/memories", s.auth(s.handleCreate))
	mux.HandleFunc("DELETE /api/memories", s.auth(s.handleClear))
	mux.HandleFunc("GET /api/memories/{id}", s.auth(s.handleGet))
	mux.HandleFunc("PUT /api/memories/{id}", s.auth(s.handleUpdate))
	mux.HandleFunc("DELETE /api/memories/{id}", s.auth(s.handleDelete))

	mux.HandleFunc("GET /api/local-embeddings/models", s.auth(s.handleLocalModels))
	mux.HandleFunc("GET /api/local-embeddings/progress", s.auth(s.handleLocalProgress))
	mux.HandleFunc("POST /api/local-embeddings/download", s.auth(s.handleLocalDownload))
	mux.HandleFunc("DELETE /api/local-embeddings/models/{modelId}", s.auth(s.handleLocalDelete))

	return mux
}

// Listen binds strictly to a loopback address and returns the bound listener.
func Listen(addr string) (net.Listener, error) {
	if err := config.ValidateLoopbackAddr(addr); err != nil {
		return nil, err
	}
	return net.Listen("tcp", addr)
}

// Serve runs the HTTP server until ctx is cancelled, then shuts down gracefully.
func (s *Server) Serve(ctx context.Context, ln net.Listener) error {
	if strings.TrimSpace(s.Token) == "" {
		return errors.New("daemon server requires a non-empty bearer token")
	}
	s.mu.Lock()
	s.baseCtx = ctx
	s.mu.Unlock()

	httpSrv := &http.Server{
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		BaseContext:       func(net.Listener) context.Context { return ctx },
	}
	errCh := make(chan error, 1)
	go func() {
		if err := httpSrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
			return
		}
		errCh <- nil
	}()
	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutCtx)
		return <-errCh
	case err := <-errCh:
		return err
	}
}

func (s *Server) serverContext() context.Context {
	s.mu.Lock()
	ctx := s.baseCtx
	s.mu.Unlock()
	if ctx != nil {
		return ctx
	}
	return context.Background()
}

// auth enforces fail-closed constant-time bearer token verification on every protected route.
func (s *Server) auth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if strings.TrimSpace(s.Token) == "" {
			writeError(w, http.StatusUnauthorized, "unauthorized")
			return
		}
		got := r.Header.Get("X-Tea-Memory-Token")
		if got == "" {
			if authz := r.Header.Get("Authorization"); strings.HasPrefix(authz, "Bearer ") {
				got = strings.TrimPrefix(authz, "Bearer ")
			}
		}
		if subtle.ConstantTimeCompare([]byte(got), []byte(s.Token)) != 1 {
			writeError(w, http.StatusUnauthorized, "unauthorized")
			return
		}
		next(w, r)
	}
}

func decodeJSON(w http.ResponseWriter, r *http.Request, dst any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("invalid JSON body: %w", err)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func queryInt(raw string, def int) int {
	if raw == "" {
		return def
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		return def
	}
	return n
}
