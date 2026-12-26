package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"sync"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/daemon"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/mcp"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

const (
	defaultDaemonTimeout = 60 * time.Second
	shortJobStartTimeout = 10 * time.Second
	pollRequestTimeout   = 5 * time.Second
	defaultPollInterval  = 250 * time.Millisecond
)

// cliBackend unifies --direct in-process *memory.Service access and loopback
// HTTP daemon access for both CLI commands and MCP adapters.
type cliBackend interface {
	mcp.Backend
	Get(ctx context.Context, id string) (*store.Memory, error)
	Clear(ctx context.Context, f store.ListFilter) (int64, error)
	Extract(ctx context.Context, req memory.ExtractRequest) (*memory.ExtractResult, error)
	ListArchive(ctx context.Context, runID string, limit, offset int) ([]store.ArchiveEntry, int, error)
	RestoreArchive(ctx context.Context, archiveID string) (*memory.RestoreResult, error)
	ListSleepRuns(ctx context.Context, limit int) ([]store.SleepRun, error)
	PreviewSleepCycle(ctx context.Context) (*memory.SleepPreviewReport, error)
	RunRebuild(ctx context.Context, progress io.Writer) error
	RunSleep(ctx context.Context, progress io.Writer) (*store.SleepRun, error)
	Close()
}

func openBackend(ctx context.Context, gf *appFlags, cfg *config.Config) (cliBackend, error) {
	if gf.direct {
		db, local, svc, err := openDirect(cfg)
		if err != nil {
			return nil, err
		}
		return &directBackend{db: db, local: local, svc: svc}, nil
	}
	cl, err := ensureClient(ctx, cfg)
	if err != nil {
		return nil, err
	}
	return newDaemonBackend(cl, cfg), nil
}

type directBackend struct {
	db    *store.DB
	local *localembed.Runner
	svc   *memory.Service
}

func (d *directBackend) Search(ctx context.Context, req memory.SearchRequest) (*memory.SearchResult, error) {
	return d.svc.Search(ctx, req)
}
func (d *directBackend) Retrieve(ctx context.Context, req memory.RetrieveRequest) (*memory.RetrieveResult, error) {
	return d.svc.Retrieve(ctx, req)
}
func (d *directBackend) Create(ctx context.Context, in store.CreateInput) (*memory.CreateResult, error) {
	return d.svc.Create(ctx, in)
}
func (d *directBackend) List(ctx context.Context, f store.ListFilter) ([]store.Memory, int, error) {
	return d.svc.List(ctx, f)
}
func (d *directBackend) Get(ctx context.Context, id string) (*store.Memory, error) {
	return d.svc.Get(ctx, id)
}
func (d *directBackend) Update(ctx context.Context, id string, in store.UpdateInput) (*store.Memory, error) {
	return d.svc.Update(ctx, id, in)
}
func (d *directBackend) Delete(ctx context.Context, id string) error {
	return d.svc.Delete(ctx, id)
}
func (d *directBackend) Clear(ctx context.Context, f store.ListFilter) (int64, error) {
	return d.svc.Clear(ctx, f)
}
func (d *directBackend) Extract(ctx context.Context, req memory.ExtractRequest) (*memory.ExtractResult, error) {
	return d.svc.Extract(ctx, req)
}
func (d *directBackend) Status(ctx context.Context) (*memory.ServiceStatus, error) {
	return d.svc.Status(ctx)
}
func (d *directBackend) Stats(ctx context.Context) (*store.Stats, error) {
	return d.svc.Stats(ctx)
}
func (d *directBackend) ListArchive(ctx context.Context, runID string, limit, offset int) ([]store.ArchiveEntry, int, error) {
	return d.svc.ListArchive(ctx, runID, limit, offset)
}
func (d *directBackend) RestoreArchive(ctx context.Context, archiveID string) (*memory.RestoreResult, error) {
	return d.svc.RestoreArchive(ctx, archiveID)
}
func (d *directBackend) SleepStatus(ctx context.Context) (*memory.SleepStatus, error) {
	return d.svc.SleepStatus(ctx)
}
func (d *directBackend) ListSleepRuns(ctx context.Context, limit int) ([]store.SleepRun, error) {
	return d.svc.ListSleepRuns(ctx, limit)
}
func (d *directBackend) PreviewSleepCycle(ctx context.Context) (*memory.SleepPreviewReport, error) {
	return d.svc.PreviewSleepCycle(ctx)
}
func (d *directBackend) RunRebuild(ctx context.Context, _ io.Writer) error {
	return d.svc.RebuildEmbeddings(ctx)
}
func (d *directBackend) RunSleep(ctx context.Context, _ io.Writer) (*store.SleepRun, error) {
	return d.svc.RunSleepCycle(ctx, "manual")
}
func (d *directBackend) Close() {
	d.svc.Close()
	d.local.Close()
	_ = d.db.Close()
}

type daemonBackend struct {
	mu           sync.Mutex
	cl           *daemon.Client
	ensureFn     func(context.Context) (*daemon.Client, error)
	pollInterval time.Duration
}

func newDaemonBackend(cl *daemon.Client, cfg *config.Config) *daemonBackend {
	return &daemonBackend{
		cl: cl,
		ensureFn: func(ctx context.Context) (*daemon.Client, error) {
			return ensureClient(ctx, cfg)
		},
		pollInterval: defaultPollInterval,
	}
}

func (b *daemonBackend) interval() time.Duration {
	if b.pollInterval > 0 {
		return b.pollInterval
	}
	return defaultPollInterval
}

func (b *daemonBackend) Close() {}

func (b *daemonBackend) doJSON(ctx context.Context, timeout time.Duration, method, path string, body, dst any) (*daemon.Client, error) {
	b.mu.Lock()
	cl := b.cl
	b.mu.Unlock()

	if cl == nil {
		fresh, err := b.refresh(ctx)
		if err != nil {
			return nil, err
		}
		cl = fresh
	}
	err := cl.DoJSONWithTimeout(ctx, timeout, method, path, body, dst)
	if err == nil || !shouldReconnectDaemon(ctx, err) {
		return cl, err
	}
	fresh, rerr := b.refresh(ctx)
	if rerr != nil {
		return cl, err
	}
	return fresh, fresh.DoJSONWithTimeout(ctx, timeout, method, path, body, dst)
}

func (b *daemonBackend) refresh(ctx context.Context) (*daemon.Client, error) {
	if b.ensureFn == nil {
		return nil, errors.New("daemon reconnect unavailable")
	}
	fresh, err := b.ensureFn(ctx)
	if err != nil {
		return nil, err
	}
	b.mu.Lock()
	b.cl = fresh
	b.mu.Unlock()
	return fresh, nil
}

// shouldReconnectDaemon allows a single refresh+retry strictly on HTTP 401
// (rotated per-launch token) or non-timeout connection failures. Request
// timeouts and non-401 HTTP errors (including 409 Conflict) never retry so
// non-idempotent POST writes cannot execute twice.
func shouldReconnectDaemon(ctx context.Context, err error) bool {
	if err == nil || ctx.Err() != nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return false
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return false
	}
	var httpErr *daemon.HTTPStatusError
	if errors.As(err, &httpErr) {
		return httpErr.StatusCode == http.StatusUnauthorized
	}
	var synErr *json.SyntaxError
	var typeErr *json.UnmarshalTypeError
	if errors.As(err, &synErr) || errors.As(err, &typeErr) {
		return false
	}
	return true
}

func (b *daemonBackend) Search(ctx context.Context, req memory.SearchRequest) (*memory.SearchResult, error) {
	var out memory.SearchResult
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodPost, "/api/memories/search", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) Retrieve(ctx context.Context, req memory.RetrieveRequest) (*memory.RetrieveResult, error) {
	var out memory.RetrieveResult
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodPost, "/api/memories/retrieve", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) Create(ctx context.Context, in store.CreateInput) (*memory.CreateResult, error) {
	var out memory.CreateResult
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodPost, "/api/memories", map[string]any{
		"content":   in.Content,
		"metadata":  in.Metadata,
		"threadId":  in.ThreadID,
		"messageId": in.MessageID,
		"userId":    in.UserID,
		"agentId":   in.AgentID,
		"projectId": in.ProjectID,
	}, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) List(ctx context.Context, f store.ListFilter) ([]store.Memory, int, error) {
	q := scopeQuery(f)
	if f.Limit > 0 {
		q.Set("limit", strconv.Itoa(f.Limit))
	}
	if f.Offset > 0 {
		q.Set("offset", strconv.Itoa(f.Offset))
	}
	var out struct {
		Items []store.Memory `json:"items"`
		Total int            `json:"total"`
	}
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, "/api/memories?"+q.Encode(), nil, &out); err != nil {
		return nil, 0, err
	}
	return out.Items, out.Total, nil
}

func (b *daemonBackend) Get(ctx context.Context, id string) (*store.Memory, error) {
	var out store.Memory
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, "/api/memories/"+url.PathEscape(id), nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) Update(ctx context.Context, id string, in store.UpdateInput) (*store.Memory, error) {
	var out store.Memory
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodPut, "/api/memories/"+url.PathEscape(id), map[string]any{
		"content":  in.Content,
		"metadata": in.Metadata,
	}, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) Delete(ctx context.Context, id string) error {
	_, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodDelete, "/api/memories/"+url.PathEscape(id), nil, nil)
	return err
}

func (b *daemonBackend) Clear(ctx context.Context, f store.ListFilter) (int64, error) {
	path := "/api/memories"
	if enc := scopeQuery(f).Encode(); enc != "" {
		path += "?" + enc
	}
	var out struct {
		Deleted int64 `json:"deleted"`
	}
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodDelete, path, nil, &out); err != nil {
		return 0, err
	}
	return out.Deleted, nil
}

func (b *daemonBackend) Extract(ctx context.Context, req memory.ExtractRequest) (*memory.ExtractResult, error) {
	var out memory.ExtractResult
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodPost, "/api/memories/extract", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) Status(ctx context.Context) (*memory.ServiceStatus, error) {
	var out memory.ServiceStatus
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, "/api/memories/status", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) Stats(ctx context.Context) (*store.Stats, error) {
	var out store.Stats
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, "/api/memories/stats", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) ListArchive(ctx context.Context, runID string, limit, offset int) ([]store.ArchiveEntry, int, error) {
	q := url.Values{}
	setIfNonEmpty(q, "runId", runID)
	if limit > 0 {
		q.Set("limit", strconv.Itoa(limit))
	}
	if offset > 0 {
		q.Set("offset", strconv.Itoa(offset))
	}
	path := "/api/memories/archive"
	if enc := q.Encode(); enc != "" {
		path += "?" + enc
	}
	var out struct {
		Items []store.ArchiveEntry `json:"items"`
		Total int                  `json:"total"`
	}
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, path, nil, &out); err != nil {
		return nil, 0, err
	}
	return out.Items, out.Total, nil
}

func (b *daemonBackend) RestoreArchive(ctx context.Context, archiveID string) (*memory.RestoreResult, error) {
	var out memory.RestoreResult
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodPost, "/api/memories/archive/"+url.PathEscape(archiveID)+"/restore", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) SleepStatus(ctx context.Context) (*memory.SleepStatus, error) {
	var out memory.SleepStatus
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, "/api/memories/sleep/status", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (b *daemonBackend) ListSleepRuns(ctx context.Context, limit int) ([]store.SleepRun, error) {
	var out struct {
		Runs []store.SleepRun `json:"runs"`
	}
	if _, err := b.doJSON(ctx, defaultDaemonTimeout, http.MethodGet, "/api/memories/sleep/runs?limit="+strconv.Itoa(limit), nil, &out); err != nil {
		return nil, err
	}
	return out.Runs, nil
}

// PreviewSleepCycle runs synchronous read-only preview bounded by caller ctx (no 60s cap).
func (b *daemonBackend) PreviewSleepCycle(ctx context.Context) (*memory.SleepPreviewReport, error) {
	var out struct {
		Success bool                      `json:"success"`
		Report  memory.SleepPreviewReport `json:"report"`
	}
	if _, err := b.doJSON(ctx, 0, http.MethodPost, "/api/memories/sleep/preview", nil, &out); err != nil {
		return nil, err
	}
	return &out.Report, nil
}

func scopeQuery(f store.ListFilter) url.Values {
	q := url.Values{}
	setIfNonEmpty(q, "projectId", f.ProjectID)
	setIfNonEmpty(q, "agentId", f.AgentID)
	setIfNonEmpty(q, "userId", f.UserID)
	setIfNonEmpty(q, "threadId", f.ThreadID)
	return q
}
