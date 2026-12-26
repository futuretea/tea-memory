package mcp

import (
	"bufio"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

const (
	protocolVersion = "2025-03-26"
	maxMessageBytes = 4 << 20
	mcpInstructions = "Use memory_retrieve (with projectId when inside a repository) before answering questions that depend on user preferences, past decisions, or project conventions. Use memory_add only for durable preferences, architecture decisions, and recurring pitfalls—never store secrets, ephemeral debugging noise, or raw source files. Use memory_update or memory_delete when older memories are superseded."
)

// Backend abstracts memory operations for the MCP adapter so it can run either
// in-process against *memory.Service (--direct) or over the local loopback daemon.
type Backend interface {
	Search(ctx context.Context, req memory.SearchRequest) (*memory.SearchResult, error)
	Retrieve(ctx context.Context, req memory.RetrieveRequest) (*memory.RetrieveResult, error)
	Create(ctx context.Context, in store.CreateInput) (*memory.CreateResult, error)
	List(ctx context.Context, f store.ListFilter) ([]store.Memory, int, error)
	Update(ctx context.Context, id string, in store.UpdateInput) (*store.Memory, error)
	Delete(ctx context.Context, id string) error
	Status(ctx context.Context) (*memory.ServiceStatus, error)
	Stats(ctx context.Context) (*store.Stats, error)
	SleepStatus(ctx context.Context) (*memory.SleepStatus, error)
}

// Server implements MCP JSON-RPC 2.0 over stdio and loopback Streamable HTTP.
type Server struct {
	Backend Backend
	Version string
	Token   string // required for HTTP transport (fail-closed when empty)
}

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// ServeStdio reads newline-delimited JSON-RPC 2.0 frames from in and writes responses to out.
func (s *Server) ServeStdio(ctx context.Context, in io.Reader, out io.Writer) error {
	reader := bufio.NewReaderSize(in, 64*1024)
	enc := json.NewEncoder(out)
	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		line, err := readBoundedLine(reader, maxMessageBytes)
		if errors.Is(err, io.EOF) && len(line) == 0 {
			return nil
		}
		if err != nil && !errors.Is(err, io.EOF) {
			if errors.Is(err, errLineTooLong) {
				_ = enc.Encode(&rpcResponse{
					JSONRPC: "2.0",
					Error:   &rpcError{Code: -32600, Message: "request exceeds maximum size"},
				})
				continue
			}
			return err
		}
		trimmed := strings.TrimSpace(string(line))
		if trimmed != "" {
			if resp := s.HandleMessage(ctx, []byte(trimmed)); resp != nil {
				if werr := enc.Encode(resp); werr != nil {
					return werr
				}
			}
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
	}
}

var errLineTooLong = errors.New("mcp frame exceeds max size")

func readBoundedLine(r *bufio.Reader, maxBytes int) ([]byte, error) {
	var buf []byte
	for {
		chunk, isPrefix, err := r.ReadLine()
		if len(chunk) > 0 {
			if len(buf)+len(chunk) > maxBytes {
				// Drain remainder of oversized line so framing stays aligned.
				for isPrefix && err == nil {
					_, isPrefix, err = r.ReadLine()
				}
				return nil, errLineTooLong
			}
			buf = append(buf, chunk...)
		}
		if err != nil {
			return buf, err
		}
		if !isPrefix {
			return buf, nil
		}
	}
}

// HTTPHandler exposes a fail-closed authenticated loopback Streamable HTTP endpoint at POST /mcp.
func (s *Server) HTTPHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/mcp", s.handleHTTP)
	return mux
}

func (s *Server) handleHTTP(w http.ResponseWriter, r *http.Request) {
	if strings.TrimSpace(s.Token) == "" {
		http.Error(w, `{"error":"unauthorized"}`, http.StatusUnauthorized)
		return
	}
	if origin := strings.TrimSpace(r.Header.Get("Origin")); origin != "" && !isLoopbackOrigin(origin) {
		http.Error(w, `{"error":"forbidden origin"}`, http.StatusForbidden)
		return
	}
	got := r.Header.Get("X-Tea-Memory-Token")
	if got == "" {
		if authz := r.Header.Get("Authorization"); strings.HasPrefix(authz, "Bearer ") {
			got = strings.TrimPrefix(authz, "Bearer ")
		}
	}
	if subtle.ConstantTimeCompare([]byte(got), []byte(s.Token)) != 1 {
		http.Error(w, `{"error":"unauthorized"}`, http.StatusUnauthorized)
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxMessageBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(&rpcResponse{
			JSONRPC: "2.0",
			Error:   &rpcError{Code: -32700, Message: "invalid request body"},
		})
		return
	}
	resp := s.HandleMessage(r.Context(), raw)
	if resp == nil {
		w.WriteHeader(http.StatusAccepted)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func isLoopbackOrigin(origin string) bool {
	u, err := url.Parse(origin)
	if err != nil {
		return false
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return false
	}
	h := strings.ToLower(u.Hostname())
	return h == "127.0.0.1" || h == "localhost" || h == "::1"
}

// HandleMessage processes one JSON-RPC 2.0 request and returns nil for notifications.
func (s *Server) HandleMessage(ctx context.Context, raw []byte) *rpcResponse {
	var req rpcRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return &rpcResponse{
			JSONRPC: "2.0",
			Error:   &rpcError{Code: -32700, Message: "parse error: " + err.Error()},
		}
	}
	if req.JSONRPC != "2.0" || strings.TrimSpace(req.Method) == "" {
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Error:   &rpcError{Code: -32600, Message: "invalid JSON-RPC 2.0 request"},
		}
	}
	// JSON-RPC notifications omit "id" and expect no response.
	isNotification := len(req.ID) == 0 || string(req.ID) == "null"

	switch req.Method {
	case "notifications/initialized", "notifications/cancelled":
		return nil
	case "initialize":
		ver := protocolVersion
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		if len(req.Params) > 0 && json.Unmarshal(req.Params, &p) == nil {
			if p.ProtocolVersion == "2024-11-05" || p.ProtocolVersion == "2025-03-26" {
				ver = p.ProtocolVersion
			}
		}
		v := s.Version
		if v == "" {
			v = "0.1.0-dev"
		}
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"protocolVersion": ver,
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": "tea-memory", "version": v},
				"instructions":    mcpInstructions,
			},
		}
	case "ping":
		if isNotification {
			return nil
		}
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{}}
	case "tools/list":
		if isNotification {
			return nil
		}
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{"tools": toolDefinitions()}}
	case "tools/call":
		if isNotification {
			return nil
		}
		res, rpcErr := s.callTool(ctx, req.Params)
		if rpcErr != nil {
			return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Error: rpcErr}
		}
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Result: res}
	default:
		if isNotification {
			return nil
		}
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Error:   &rpcError{Code: -32601, Message: fmt.Sprintf("method not found: %s", req.Method)},
		}
	}
}
