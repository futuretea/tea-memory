package daemon

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
)

// Meta records the active loopback daemon's address, PID, version, and per-launch bearer token.
type Meta struct {
	PID       int    `json:"pid"`
	Addr      string `json:"addr"`
	Token     string `json:"token"`
	Version   string `json:"version,omitempty"`
	StartedAt string `json:"startedAt"`
}

// WriteMeta atomically writes daemon.json via a unique temp file with 0600 permissions.
func WriteMeta(path string, meta Meta) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".daemon-meta-*.tmp")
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
	if _, err := tmp.Write(append(b, '\n')); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpPath, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

// ReadMeta reads daemon.json.
func ReadMeta(path string) (*Meta, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Meta
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// Client speaks authenticated HTTP to the local tea-memory daemon.
type Client struct {
	BaseURL string
	Token   string
	HTTP    *http.Client
}

// NewClient creates a daemon HTTP client from Meta.
func NewClient(meta *Meta) *Client {
	return &Client{
		BaseURL: "http://" + meta.Addr,
		Token:   meta.Token,
		HTTP:    &http.Client{Timeout: 60 * time.Second},
	}
}

// Healthy verifies the daemon answers authenticated /api/memories/status.
func (c *Client) Healthy(ctx context.Context) bool {
	var out map[string]any
	return c.DoJSON(ctx, http.MethodGet, "/api/memories/status", nil, &out) == nil
}

// HTTPStatusError represents a non-2xx HTTP response from the local daemon.
type HTTPStatusError struct {
	StatusCode int
	Message    string
}

func (e *HTTPStatusError) Error() string {
	return fmt.Sprintf("HTTP %d: %s", e.StatusCode, e.Message)
}

// DoJSON sends an authenticated JSON request and decodes the response into dst when non-nil.
func (c *Client) DoJSON(ctx context.Context, method, path string, body any, dst any) error {
	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 60 * time.Second}
	}
	return c.doJSONWithClient(ctx, hc, method, path, body, dst)
}

// DoJSONWithTimeout sends an authenticated JSON request with a per-call timeout.
// A timeout <= 0 disables the fixed HTTP client cap and bounds the request solely by ctx.
func (c *Client) DoJSONWithTimeout(ctx context.Context, timeout time.Duration, method, path string, body any, dst any) error {
	reqCtx := ctx
	var cancel context.CancelFunc
	if timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	hc := &http.Client{Timeout: 0}
	if c.HTTP != nil {
		hc.Transport = c.HTTP.Transport
	}
	return c.doJSONWithClient(reqCtx, hc, method, path, body, dst)
}

func (c *Client) doJSONWithClient(ctx context.Context, hc *http.Client, method, path string, body any, dst any) error {
	var reader io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, reader)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.Token != "" {
		req.Header.Set("X-Tea-Memory-Token", c.Token)
	}
	resp, err := hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var errBody struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(raw, &errBody) == nil && errBody.Error != "" {
			return &HTTPStatusError{StatusCode: resp.StatusCode, Message: errBody.Error}
		}
		return &HTTPStatusError{StatusCode: resp.StatusCode, Message: strings.TrimSpace(string(raw))}
	}
	if dst != nil && len(bytes.TrimSpace(raw)) > 0 {
		return json.Unmarshal(raw, dst)
	}
	return nil
}

const DefaultLockWaitTimeout = 15 * time.Second

// WaitLockReleased polls without creating directories or lock files until
// daemon.lock is no longer held (or does not exist).
func WaitLockReleased(ctx context.Context, lockPath string, timeout time.Duration) error {
	if timeout <= 0 {
		timeout = DefaultLockWaitTimeout
	}
	deadline := time.Now().Add(timeout)
	for {
		held, err := IsLockHeld(lockPath)
		if err != nil {
			return err
		}
		if !held {
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("timed out waiting for daemon lock release (%s)", lockPath)
		}
		timer := time.NewTimer(50 * time.Millisecond)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}
}

// RunningClient returns a Client if a healthy daemon is already running, else nil.
func RunningClient(ctx context.Context, cfg *config.Config) *Client {
	meta, err := ReadMeta(cfg.DaemonMetaPath())
	if err != nil || meta.Addr == "" {
		return nil
	}
	cl := NewClient(meta)
	probeCtx, cancel := context.WithTimeout(ctx, 1*time.Second)
	ok := cl.Healthy(probeCtx)
	cancel()
	if !ok {
		return nil
	}
	return cl
}

// EnsureRunning returns a healthy Client to the local daemon, lazily spawning
// `exePath --data-dir <dir> serve --listen <addr>` in the background when none is running.
func EnsureRunning(ctx context.Context, cfg *config.Config, exePath string) (*Client, error) {
	if cl := RunningClient(ctx, cfg); cl != nil {
		return cl, nil
	}
	if err := os.MkdirAll(cfg.DataDir, 0o700); err != nil {
		return nil, err
	}
	logFile, err := os.OpenFile(filepath.Join(cfg.DataDir, "daemon.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(exePath, "--data-dir", cfg.DataDir, "serve", "--listen", cfg.ListenAddr)
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	detachProc(cmd)
	if err := cmd.Start(); err != nil {
		_ = logFile.Close()
		return nil, fmt.Errorf("spawn daemon: %w", err)
	}
	_ = logFile.Close()
	_ = cmd.Process.Release()

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if cl := RunningClient(ctx, cfg); cl != nil {
			return cl, nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	return nil, errors.New("timed out waiting for tea-memory daemon to become ready")
}
