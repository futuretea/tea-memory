package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/memory"
	"github.com/futuretea/tea-memory/internal/store"
)

func newTestServer(t *testing.T) *Server {
	t.Helper()
	db, err := store.Open(filepath.Join(t.TempDir(), "memory.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	cfg := config.Default(t.TempDir())
	cfg.Memory.EmbeddingModel = "disabled"
	emb := &embeddings.Client{Cfg: func() *config.Config { return cfg }}
	svc := memory.NewService(db, func() *config.Config { return cfg }, emb)
	t.Cleanup(svc.Close)
	return &Server{Backend: svc, Version: "0.1.0-test", Token: "test-mcp-token"}
}

func TestMCPStdioLifecycleAndTools(t *testing.T) {
	srv := newTestServer(t)
	input := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_add","arguments":{"content":"User prefers zero-CGO Go binaries","projectId":"tea-memory"}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"memory_search","arguments":{"query":"zero-CGO Go","projectId":"tea-memory"}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"memory_retrieve","arguments":{"message":"Go binaries","projectId":"tea-memory"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"memory_status","arguments":{}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.ServeStdio(context.Background(), strings.NewReader(input), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	// 6 responses (notification produces no response).
	if len(lines) != 6 {
		t.Fatalf("expected 6 JSON-RPC responses, got %d:\n%s", len(lines), out.String())
	}

	var initResp rpcResponse
	if err := json.Unmarshal([]byte(lines[0]), &initResp); err != nil || initResp.Error != nil {
		t.Fatalf("unexpected initialize response: %s", lines[0])
	}
	initResult, _ := initResp.Result.(map[string]any)
	instr, _ := initResult["instructions"].(string)
	if !strings.Contains(instr, "memory_retrieve") || !strings.Contains(instr, "memory_add") {
		t.Fatalf("expected MCP initialize instructions guiding memory_retrieve/memory_add, got %q", instr)
	}
	if !strings.Contains(lines[1], `"memory_search"`) || !strings.Contains(lines[1], `"memory_retrieve"`) {
		t.Fatalf("expected tool definitions in tools/list: %s", lines[1])
	}
	if !strings.Contains(lines[2], "zero-CGO Go binaries") {
		t.Fatalf("expected created memory in memory_add response: %s", lines[2])
	}
	if !strings.Contains(lines[3], "zero-CGO Go binaries") {
		t.Fatalf("expected search hit in memory_search response: %s", lines[3])
	}
	if !strings.Contains(lines[4], "## Relevant Memories") {
		t.Fatalf("expected formatted context in memory_retrieve response: %s", lines[4])
	}
	if !strings.Contains(lines[5], `\"sleep\"`) {
		t.Fatalf("expected sleep status in memory_status response: %s", lines[5])
	}
}

func TestMCPHTTPAuthAndOriginGuard(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.HTTPHandler())
	defer ts.Close()

	body := `{"jsonrpc":"2.0","id":1,"method":"ping"}`

	// Unauthenticated request -> 401.
	resp, err := http.Post(ts.URL+"/mcp", "application/json", strings.NewReader(body))
	if err != nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	// Cross-origin browser request -> 403 even with token.
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/mcp", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-mcp-token")
	req.Header.Set("Origin", "https://evil.example.com")
	resp, err = ts.Client().Do(req)
	if err != nil || resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for non-loopback origin, got %v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	// Valid loopback authenticated request -> 200 OK.
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/mcp", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-mcp-token")
	req.Header.Set("Origin", "http://127.0.0.1:3000")
	resp, err = ts.Client().Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %v err=%v", resp, err)
	}
	_ = resp.Body.Close()

	// Non-HTTP scheme with loopback host must be rejected.
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/mcp", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer test-mcp-token")
	req.Header.Set("Origin", "javascript://127.0.0.1")
	resp, err = ts.Client().Do(req)
	if err != nil || resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for non-http origin scheme, got %v err=%v", resp, err)
	}
	_ = resp.Body.Close()
}

func TestMCPStdioOversizedFrameRecovery(t *testing.T) {
	srv := newTestServer(t)
	oversized := strings.Repeat("a", maxMessageBytes+128)
	input := oversized + "\n" + `{"jsonrpc":"2.0","id":7,"method":"ping"}` + "\n"

	var out bytes.Buffer
	if err := srv.ServeStdio(context.Background(), strings.NewReader(input), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 responses (size error + recovered ping), got %d: %s", len(lines), out.String())
	}
	var errResp, okResp rpcResponse
	if err := json.Unmarshal([]byte(lines[0]), &errResp); err != nil || errResp.Error == nil || errResp.Error.Code != -32600 {
		t.Fatalf("expected -32600 oversized frame error, got %s", lines[0])
	}
	if err := json.Unmarshal([]byte(lines[1]), &okResp); err != nil || okResp.Error != nil || string(okResp.ID) != "7" {
		t.Fatalf("expected clean recovery on subsequent ping frame, got %s", lines[1])
	}
}
