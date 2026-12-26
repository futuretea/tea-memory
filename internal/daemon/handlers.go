package daemon

import (
	"errors"
	"net/http"
	"os"
	"strings"

	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	resp := map[string]any{"ok": true, "pid": os.Getpid()}
	if s.Version != "" {
		resp["version"] = s.Version
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleShutdown(w http.ResponseWriter, _ *http.Request) {
	if s.OnShutdown == nil {
		writeError(w, http.StatusServiceUnavailable, "shutdown unavailable")
		return
	}
	onShutdown := s.OnShutdown
	defer func() { go onShutdown() }()
	writeJSON(w, http.StatusAccepted, map[string]any{"success": true, "pid": os.Getpid()})
}

func (s *Server) handleConfig(w http.ResponseWriter, _ *http.Request) {
	if s.Cfg == nil || s.Cfg() == nil {
		writeError(w, http.StatusInternalServerError, "config unavailable")
		return
	}
	writeJSON(w, http.StatusOK, s.Cfg().SanitizedMap())
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	st, err := s.Svc.Status(r.Context())
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	st, err := s.Svc.Stats(r.Context())
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleList(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	limit := queryInt(q.Get("limit"), 100)
	if limit <= 0 {
		limit = 100
	}
	if limit > maxListLimit {
		limit = maxListLimit
	}
	offset := queryInt(q.Get("offset"), 0)
	f := store.ListFilter{
		ThreadID:  q.Get("threadId"),
		UserID:    q.Get("userId"),
		AgentID:   q.Get("agentId"),
		ProjectID: q.Get("projectId"),
		Limit:     limit,
		Offset:    offset,
	}
	items, total, err := s.Svc.List(r.Context(), f)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"items":  items,
		"total":  total,
		"limit":  limit,
		"offset": offset,
	})
}

func (s *Server) handleCreate(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Content   string               `json:"content"`
		Metadata  store.MemoryMetadata `json:"metadata"`
		ThreadID  string               `json:"threadId"`
		MessageID string               `json:"messageId"`
		UserID    string               `json:"userId"`
		AgentID   string               `json:"agentId"`
		ProjectID string               `json:"projectId"`
	}
	if err := decodeJSON(w, r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(in.Content) == "" {
		writeError(w, http.StatusBadRequest, "content is required")
		return
	}
	res, err := s.Svc.Create(r.Context(), store.CreateInput{
		Content:   in.Content,
		Metadata:  in.Metadata,
		ThreadID:  in.ThreadID,
		MessageID: in.MessageID,
		UserID:    in.UserID,
		AgentID:   in.AgentID,
		ProjectID: in.ProjectID,
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, res)
}

func (s *Server) handleGet(w http.ResponseWriter, r *http.Request) {
	m, err := s.Svc.Get(r.Context(), r.PathValue("id"))
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "memory not found")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, m)
}

func (s *Server) handleUpdate(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Content  *string               `json:"content"`
		Metadata *store.MemoryMetadata `json:"metadata"`
	}
	if err := decodeJSON(w, r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	m, err := s.Svc.Update(r.Context(), r.PathValue("id"), store.UpdateInput{
		Content:  in.Content,
		Metadata: in.Metadata,
	})
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "memory not found")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, m)
}

func (s *Server) handleDelete(w http.ResponseWriter, r *http.Request) {
	err := s.Svc.Delete(r.Context(), r.PathValue("id"))
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "memory not found")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleClear(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	n, err := s.Svc.Clear(r.Context(), store.ListFilter{
		ThreadID:  q.Get("threadId"),
		UserID:    q.Get("userId"),
		AgentID:   q.Get("agentId"),
		ProjectID: q.Get("projectId"),
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": n})
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	var req memory.SearchRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(req.Query) == "" {
		writeError(w, http.StatusBadRequest, "query is required")
		return
	}
	res, err := s.Svc.Search(r.Context(), req)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleRetrieve(w http.ResponseWriter, r *http.Request) {
	var req memory.RetrieveRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(req.Message) == "" {
		writeError(w, http.StatusBadRequest, "message is required")
		return
	}
	res, err := s.Svc.Retrieve(r.Context(), req)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleExtract(w http.ResponseWriter, r *http.Request) {
	var req memory.ExtractRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	res, err := s.Svc.Extract(r.Context(), req)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleRebuildProgress(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.Svc.RebuildProgress())
}

func (s *Server) handleRebuild(w http.ResponseWriter, _ *http.Request) {
	prog, err := s.Svc.StartRebuild()
	if err != nil {
		switch {
		case errors.Is(err, memory.ErrRebuildBusy), errors.Is(err, memory.ErrSleepBusy):
			writeError(w, http.StatusConflict, err.Error())
		case errors.Is(err, memory.ErrServiceClosed):
			writeError(w, http.StatusServiceUnavailable, err.Error())
		case errors.Is(err, embeddings.ErrNoProvider):
			writeError(w, http.StatusBadRequest, err.Error())
		default:
			writeError(w, http.StatusBadRequest, err.Error())
		}
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]any{
		"success": true,
		"jobId":   prog.JobID,
		"status":  prog.Status,
		"rebuild": prog,
	})
}

func (s *Server) handleCancelRebuild(w http.ResponseWriter, _ *http.Request) {
	s.Svc.CancelRebuild()
	writeJSON(w, http.StatusOK, map[string]any{"success": true, "message": "rebuild cancelled"})
}

func (s *Server) handleListArchive(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	items, total, err := s.Svc.ListArchive(r.Context(), q.Get("runId"), queryInt(q.Get("limit"), 50), queryInt(q.Get("offset"), 0))
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"items": items, "total": total})
}

func (s *Server) handleRestoreArchive(w http.ResponseWriter, r *http.Request) {
	res, err := s.Svc.RestoreArchive(r.Context(), r.PathValue("id"))
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "archive entry not found")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleSleepStatus(w http.ResponseWriter, r *http.Request) {
	st, err := s.Svc.SleepStatus(r.Context())
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleSleepRun(w http.ResponseWriter, _ *http.Request) {
	run, err := s.Svc.StartSleepCycle("manual")
	if err != nil {
		var busy *memory.SleepBusyError
		switch {
		case errors.As(err, &busy):
			resp := map[string]any{"error": busy.Error()}
			if busy.RunID != "" {
				resp["currentRunId"] = busy.RunID
			}
			writeJSON(w, http.StatusConflict, resp)
		case errors.Is(err, memory.ErrSleepRebuilding):
			writeError(w, http.StatusConflict, err.Error())
		case errors.Is(err, memory.ErrServiceClosed):
			writeError(w, http.StatusServiceUnavailable, err.Error())
		default:
			writeError(w, http.StatusInternalServerError, err.Error())
		}
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]any{
		"success": true,
		"runId":   run.ID,
		"status":  run.Status,
		"run":     run,
	})
}

func (s *Server) handleSleepPreview(w http.ResponseWriter, r *http.Request) {
	report, err := s.Svc.PreviewSleepCycle(r.Context())
	if err != nil {
		switch {
		case errors.Is(err, memory.ErrSleepRebuilding):
			writeError(w, http.StatusConflict, err.Error())
		case errors.Is(err, memory.ErrServiceClosed):
			writeError(w, http.StatusServiceUnavailable, err.Error())
		default:
			writeError(w, http.StatusInternalServerError, err.Error())
		}
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"success": true, "report": report})
}

func (s *Server) handleSleepCancel(w http.ResponseWriter, _ *http.Request) {
	s.Svc.CancelSleep()
	writeJSON(w, http.StatusOK, map[string]any{"success": true})
}

func (s *Server) handleSleepRuns(w http.ResponseWriter, r *http.Request) {
	runs, err := s.Svc.ListSleepRuns(r.Context(), queryInt(r.URL.Query().Get("limit"), 20))
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"runs": runs})
}

func (s *Server) handleLocalModels(w http.ResponseWriter, _ *http.Request) {
	if s.Local == nil {
		writeJSON(w, http.StatusOK, map[string]any{"models": []localembed.ModelInfo{}})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": s.Local.ListModels()})
}

func (s *Server) handleLocalProgress(w http.ResponseWriter, _ *http.Request) {
	if s.Local == nil {
		writeJSON(w, http.StatusOK, localembed.DownloadProgress{Status: "idle"})
		return
	}
	writeJSON(w, http.StatusOK, s.Local.Progress())
}

func (s *Server) handleLocalDownload(w http.ResponseWriter, r *http.Request) {
	if s.Local == nil {
		writeError(w, http.StatusServiceUnavailable, "local embedding runner unavailable")
		return
	}
	var in struct {
		ModelID string `json:"modelId"`
	}
	if err := decodeJSON(w, r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(in.ModelID) == "" {
		writeError(w, http.StatusBadRequest, "modelId is required")
		return
	}
	if _, ok := localembed.Resolve(in.ModelID); !ok {
		writeError(w, http.StatusNotFound, "unknown local model: "+in.ModelID)
		return
	}
	dlCtx := s.serverContext()
	go func() {
		_ = s.Local.Download(dlCtx, in.ModelID)
	}()
	writeJSON(w, http.StatusAccepted, map[string]any{"success": true, "message": "download started"})
}

func (s *Server) handleLocalDelete(w http.ResponseWriter, r *http.Request) {
	if s.Local == nil {
		writeError(w, http.StatusServiceUnavailable, "local embedding runner unavailable")
		return
	}
	if err := s.Local.DeleteModel(r.PathValue("modelId")); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"success": true})
}
