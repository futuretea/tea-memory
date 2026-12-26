package mcp

import (
	"context"
	"encoding/json"
	"strings"

	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

type toolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

var mcpToolDefinitions = []toolDef{
	{
		Name:        "memory_search",
		Description: "Search stored memories semantically (with automatic CJK lexical fallback when embeddings are unavailable).",
		InputSchema: map[string]any{
			"type":     "object",
			"required": []string{"query"},
			"properties": map[string]any{
				"query":        map[string]any{"type": "string", "description": "Search query"},
				"projectId":    map[string]any{"type": "string", "description": "Rank memories preferring this project"},
				"onlyProject":  map[string]any{"type": "string", "description": "Restrict strictly to this project"},
				"agentId":      map[string]any{"type": "string", "description": "Filter by agent namespace"},
				"userId":       map[string]any{"type": "string", "description": "Filter by user namespace"},
				"limit":        map[string]any{"type": "integer", "description": "Maximum results (default 10)"},
				"threshold":    map[string]any{"type": "number", "description": "Minimum cosine similarity"},
				"tags":         map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				"rewriteQuery": map[string]any{"type": "boolean", "description": "Enable/disable LLM query rewrite"},
			},
		},
	},
	{
		Name:        "memory_retrieve",
		Description: "Retrieve relevant memories and format them as a turn-ready prompt context block with chronology and project labels.",
		InputSchema: map[string]any{
			"type":     "object",
			"required": []string{"message"},
			"properties": map[string]any{
				"message":      map[string]any{"type": "string", "description": "Current user turn message"},
				"projectId":    map[string]any{"type": "string"},
				"onlyProject":  map[string]any{"type": "string"},
				"agentId":      map[string]any{"type": "string"},
				"userId":       map[string]any{"type": "string"},
				"limit":        map[string]any{"type": "integer"},
				"threshold":    map[string]any{"type": "number"},
				"rewriteQuery": map[string]any{"type": "boolean"},
			},
		},
	},
	{
		Name:        "memory_add",
		Description: "Persist a new durable or temporary memory (secrets are automatically redacted).",
		InputSchema: map[string]any{
			"type":     "object",
			"required": []string{"content"},
			"properties": map[string]any{
				"content":    map[string]any{"type": "string", "description": "Concise, reusable fact to remember"},
				"projectId":  map[string]any{"type": "string"},
				"agentId":    map[string]any{"type": "string"},
				"userId":     map[string]any{"type": "string"},
				"durability": map[string]any{"type": "string", "enum": []string{"permanent", "temporary"}},
				"tags":       map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				"importance": map[string]any{"type": "number"},
			},
		},
	},
	{
		Name:        "memory_list",
		Description: "List memories newest first with optional scope filters.",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"projectId": map[string]any{"type": "string"},
				"agentId":   map[string]any{"type": "string"},
				"userId":    map[string]any{"type": "string"},
				"limit":     map[string]any{"type": "integer"},
				"offset":    map[string]any{"type": "integer"},
			},
		},
	},
	{
		Name:        "memory_update",
		Description: "Update an existing memory's content and recompute its embedding vector.",
		InputSchema: map[string]any{
			"type":     "object",
			"required": []string{"id", "content"},
			"properties": map[string]any{
				"id":      map[string]any{"type": "string"},
				"content": map[string]any{"type": "string"},
			},
		},
	},
	{
		Name:        "memory_delete",
		Description: "Delete a single memory by ID.",
		InputSchema: map[string]any{
			"type":     "object",
			"required": []string{"id"},
			"properties": map[string]any{
				"id": map[string]any{"type": "string"},
			},
		},
	},
	{
		Name:        "memory_status",
		Description: "Inspect tea-memory readiness, counts, embedding alignment, and sleep consolidation status.",
		InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
	},
}

func toolDefinitions() []toolDef {
	return mcpToolDefinitions
}

func (s *Server) callTool(ctx context.Context, rawParams json.RawMessage) (map[string]any, *rpcError) {
	if s.Backend == nil {
		return toolErrorResult("memory backend unavailable"), nil
	}
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(rawParams, &params); err != nil {
		return nil, &rpcError{Code: -32602, Message: "invalid tools/call params: " + err.Error()}
	}
	args := params.Arguments
	if len(args) == 0 {
		args = []byte("{}")
	}
	switch params.Name {
	case "memory_search":
		return s.callSearch(ctx, args)
	case "memory_retrieve":
		return s.callRetrieve(ctx, args)
	case "memory_add":
		return s.callAdd(ctx, args)
	case "memory_list":
		return s.callList(ctx, args)
	case "memory_update":
		return s.callUpdate(ctx, args)
	case "memory_delete":
		return s.callDelete(ctx, args)
	case "memory_status":
		return s.callStatus(ctx)
	default:
		return nil, &rpcError{Code: -32602, Message: "unknown tool: " + params.Name}
	}
}

func (s *Server) callSearch(ctx context.Context, args json.RawMessage) (map[string]any, *rpcError) {
	var in struct {
		Query        string   `json:"query"`
		ProjectID    string   `json:"projectId"`
		OnlyProject  string   `json:"onlyProject"`
		AgentID      string   `json:"agentId"`
		UserID       string   `json:"userId"`
		Limit        int      `json:"limit"`
		Threshold    float64  `json:"threshold"`
		Tags         []string `json:"tags"`
		RewriteQuery *bool    `json:"rewriteQuery"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, &rpcError{Code: -32602, Message: err.Error()}
	}
	req := memory.SearchRequest{
		Query:        in.Query,
		ProjectID:    in.ProjectID,
		OnlyProject:  in.OnlyProject,
		AgentID:      in.AgentID,
		Limit:        in.Limit,
		Threshold:    in.Threshold,
		Tags:         in.Tags,
		RewriteQuery: in.RewriteQuery,
	}
	if in.UserID != "" {
		req.UserIDs = []string{in.UserID}
	}
	res, err := s.Backend.Search(ctx, req)
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(res), nil
}

func (s *Server) callRetrieve(ctx context.Context, args json.RawMessage) (map[string]any, *rpcError) {
	var in struct {
		Message      string   `json:"message"`
		ProjectID    string   `json:"projectId"`
		OnlyProject  string   `json:"onlyProject"`
		AgentID      string   `json:"agentId"`
		UserID       string   `json:"userId"`
		Limit        int      `json:"limit"`
		Threshold    *float64 `json:"threshold"`
		RewriteQuery *bool    `json:"rewriteQuery"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, &rpcError{Code: -32602, Message: err.Error()}
	}
	req := memory.RetrieveRequest{
		Message:      in.Message,
		ProjectID:    in.ProjectID,
		OnlyProject:  in.OnlyProject,
		AgentID:      in.AgentID,
		Limit:        in.Limit,
		Threshold:    in.Threshold,
		RewriteQuery: in.RewriteQuery,
	}
	if in.UserID != "" {
		req.UserIDs = []string{in.UserID}
	}
	res, err := s.Backend.Retrieve(ctx, req)
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(res), nil
}

func (s *Server) callAdd(ctx context.Context, args json.RawMessage) (map[string]any, *rpcError) {
	var in struct {
		Content    string   `json:"content"`
		ProjectID  string   `json:"projectId"`
		AgentID    string   `json:"agentId"`
		UserID     string   `json:"userId"`
		Durability string   `json:"durability"`
		Tags       []string `json:"tags"`
		Importance float64  `json:"importance"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, &rpcError{Code: -32602, Message: err.Error()}
	}
	if strings.TrimSpace(in.Content) == "" {
		return toolErrorResult("content is required"), nil
	}
	res, err := s.Backend.Create(ctx, store.CreateInput{
		Content:   in.Content,
		ProjectID: in.ProjectID,
		AgentID:   in.AgentID,
		UserID:    in.UserID,
		Metadata: store.MemoryMetadata{
			Source:     "mcp",
			Durability: in.Durability,
			Tags:       in.Tags,
			Importance: in.Importance,
		},
	})
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(res), nil
}

func (s *Server) callList(ctx context.Context, args json.RawMessage) (map[string]any, *rpcError) {
	var in struct {
		ProjectID string `json:"projectId"`
		AgentID   string `json:"agentId"`
		UserID    string `json:"userId"`
		Limit     int    `json:"limit"`
		Offset    int    `json:"offset"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, &rpcError{Code: -32602, Message: err.Error()}
	}
	if in.Limit <= 0 {
		in.Limit = 20
	}
	if in.Limit > 500 {
		in.Limit = 500
	}
	if in.Offset < 0 {
		in.Offset = 0
	}
	items, total, err := s.Backend.List(ctx, store.ListFilter{
		ProjectID: in.ProjectID,
		AgentID:   in.AgentID,
		UserID:    in.UserID,
		Limit:     in.Limit,
		Offset:    in.Offset,
	})
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(map[string]any{"items": items, "total": total}), nil
}

func (s *Server) callUpdate(ctx context.Context, args json.RawMessage) (map[string]any, *rpcError) {
	var in struct {
		ID      string `json:"id"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, &rpcError{Code: -32602, Message: err.Error()}
	}
	if strings.TrimSpace(in.ID) == "" || strings.TrimSpace(in.Content) == "" {
		return toolErrorResult("id and content are required"), nil
	}
	c := in.Content
	m, err := s.Backend.Update(ctx, in.ID, store.UpdateInput{Content: &c})
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(m), nil
}

func (s *Server) callDelete(ctx context.Context, args json.RawMessage) (map[string]any, *rpcError) {
	var in struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, &rpcError{Code: -32602, Message: err.Error()}
	}
	if strings.TrimSpace(in.ID) == "" {
		return toolErrorResult("id is required"), nil
	}
	if err := s.Backend.Delete(ctx, in.ID); err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(map[string]any{"deleted": true, "id": in.ID}), nil
}

func (s *Server) callStatus(ctx context.Context) (map[string]any, *rpcError) {
	st, err := s.Backend.Status(ctx)
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	stats, err := s.Backend.Stats(ctx)
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	sleepSt, err := s.Backend.SleepStatus(ctx)
	if err != nil {
		return toolErrorResult(err.Error()), nil
	}
	return toolJSONResult(map[string]any{
		"status": st,
		"stats":  stats,
		"sleep":  sleepSt,
	}), nil
}

func toolJSONResult(v any) map[string]any {
	b, _ := json.Marshal(v)
	return map[string]any{
		"content": []map[string]string{
			{"type": "text", "text": string(b)},
		},
	}
}

func toolErrorResult(msg string) map[string]any {
	return map[string]any{
		"isError": true,
		"content": []map[string]string{
			{"type": "text", "text": msg},
		},
	}
}
