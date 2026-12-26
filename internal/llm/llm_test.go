package llm

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/futuretea/tea-memory/internal/config"
)

func TestOpenAICompleteRedactsOutboundSecrets(t *testing.T) {
	var gotAuth string
	var gotBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		b, _ := json.Marshal(payload)
		gotBody = string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices": [{"message": {"content": "User prefers Go"}}],
			"usage": {"prompt_tokens": 12, "completion_tokens": 5}
		}`))
	}))
	defer srv.Close()

	cfg := config.Default(t.TempDir())
	cfg.Memory.LLMModel = "openai:gpt-4o-mini"
	cfg.Memory.Providers["openai"] = config.ProviderConfig{
		Enabled: true,
		BaseURL: srv.URL,
		APIKey:  "test-openai-key",
	}

	cl := &Client{Cfg: func() *config.Config { return cfg }}
	secretToken := "sk-" + "abcdefghijklmnopqrstuvwxyz123456"
	resp, err := cl.Complete(context.Background(), Request{
		System: "Extract facts",
		Prompt: "My token is " + secretToken + " and I love Go.",
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotAuth != "Bearer test-openai-key" {
		t.Fatalf("unexpected auth header: %q", gotAuth)
	}
	if strings.Contains(gotBody, secretToken) || !strings.Contains(gotBody, "[REDACTED]") {
		t.Fatalf("expected outbound secret redaction, got body: %s", gotBody)
	}
	if resp.Text != "User prefers Go" || resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 5 {
		t.Fatalf("unexpected response: %+v", resp)
	}
}

func TestAnthropicAndGoogleHeaders(t *testing.T) {
	t.Run("anthropic", func(t *testing.T) {
		var gotKey, gotVer string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotKey = r.Header.Get("x-api-key")
			gotVer = r.Header.Get("anthropic-version")
			_, _ = w.Write([]byte(`{
				"content": [{"type": "text", "text": "ok-anthropic"}],
				"usage": {"input_tokens": 7, "output_tokens": 3}
			}`))
		}))
		defer srv.Close()

		cfg := config.Default(t.TempDir())
		cfg.Memory.LLMModel = "anthropic:claude-haiku"
		cfg.Memory.Providers["anthropic"] = config.ProviderConfig{
			Enabled: true,
			BaseURL: srv.URL,
			APIKey:  "test-anth-key",
		}
		cl := &Client{Cfg: func() *config.Config { return cfg }}
		resp, err := cl.Complete(context.Background(), Request{System: "sys", Prompt: "hi"})
		if err != nil {
			t.Fatal(err)
		}
		if gotKey != "test-anth-key" || gotVer != "2023-06-01" || resp.Text != "ok-anthropic" || resp.Usage.InputTokens != 7 {
			t.Fatalf("unexpected anthropic result: key=%q ver=%q resp=%+v", gotKey, gotVer, resp)
		}
	})

	t.Run("google header not query", func(t *testing.T) {
		var gotKey, gotQuery string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotKey = r.Header.Get("x-goog-api-key")
			gotQuery = r.URL.RawQuery
			_, _ = w.Write([]byte(`{
				"candidates": [{"content": {"parts": [{"text": "ok-google"}]}}],
				"usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4}
			}`))
		}))
		defer srv.Close()

		cfg := config.Default(t.TempDir())
		cfg.Memory.LLMModel = "google:gemini-2.5-flash"
		cfg.Memory.Providers["google"] = config.ProviderConfig{
			Enabled: true,
			BaseURL: srv.URL,
			APIKey:  "test-goog-key",
		}
		cl := &Client{Cfg: func() *config.Config { return cfg }}
		resp, err := cl.Complete(context.Background(), Request{System: "sys", Prompt: "hi"})
		if err != nil {
			t.Fatal(err)
		}
		if gotKey != "test-goog-key" || gotQuery != "" || resp.Text != "ok-google" || resp.Usage.OutputTokens != 4 {
			t.Fatalf("unexpected google result: key=%q query=%q resp=%+v", gotKey, gotQuery, resp)
		}
	})
}

func TestProviderIsolationDisabledAndOptInTeaAuth(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("TEA_HOME", "")
	t.Setenv("OPENAI_API_KEY", "env-openai-secret")
	t.Setenv("ANTHROPIC_API_KEY", "env-anth-secret")
	t.Setenv("GOOGLE_API_KEY", "env-google-secret")

	teaDir := filepath.Join(home, ".tea")
	if err := os.MkdirAll(teaDir, 0o700); err != nil {
		t.Fatal(err)
	}
	authJSON := `{"openai":{"key":"tea-openai-secret"},"anthropic":{"key":"tea-anth-secret"}}`
	if err := os.WriteFile(filepath.Join(teaDir, "auth.json"), []byte(authJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Run("custom local ollama never receives openai tea/env key", func(t *testing.T) {
		cfg := config.Default(t.TempDir())
		cfg.ReuseTeaAuth = true
		cfg.Memory.LLMModel = "ollama:llama3"
		cfg.Memory.Providers["ollama"] = config.ProviderConfig{
			Enabled: true,
			BaseURL: "http://127.0.0.1:11434/v1",
		}
		cl := &Client{Cfg: func() *config.Config { return cfg }}
		rm, err := cl.Resolve("")
		if err != nil {
			t.Fatal(err)
		}
		if rm.APIKey != "" {
			t.Fatalf("custom local provider leaked API key: %q", rm.APIKey)
		}
	})

	t.Run("custom anthropic-typed remote proxy never receives ANTHROPIC_API_KEY", func(t *testing.T) {
		cfg := config.Default(t.TempDir())
		cfg.ReuseTeaAuth = true
		cfg.Memory.LLMModel = "myproxy:claude-3"
		cfg.Memory.Providers["myproxy"] = config.ProviderConfig{
			Enabled: true,
			Type:    "anthropic",
			BaseURL: "https://myproxy.example.com/v1",
		}
		cl := &Client{Cfg: func() *config.Config { return cfg }}
		if _, err := cl.Resolve(""); !errors.Is(err, ErrNoModel) {
			t.Fatalf("expected ErrNoModel without explicit custom apiKey, got %v", err)
		}
	})

	t.Run("disabled provider is rejected", func(t *testing.T) {
		cfg := config.Default(t.TempDir())
		cfg.Memory.LLMModel = "openai:gpt-4o-mini"
		cfg.Memory.Providers["openai"] = config.ProviderConfig{
			Enabled: false,
			APIKey:  "explicit-key",
		}
		cl := &Client{Cfg: func() *config.Config { return cfg }}
		if _, err := cl.Resolve(""); !errors.Is(err, ErrNoModel) {
			t.Fatalf("expected disabled provider to fail with ErrNoModel, got %v", err)
		}
	})

	t.Run("opt-in reuseTeaAuth works for canonical provider and official alias", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "")
		cfg := config.Default(t.TempDir())
		cfg.ReuseTeaAuth = false
		cfg.Memory.LLMModel = "claude:claude-haiku"
		cl := &Client{Cfg: func() *config.Config { return cfg }}
		if _, err := cl.Resolve(""); !errors.Is(err, ErrNoModel) {
			t.Fatalf("expected ErrNoModel when reuseTeaAuth=false, got %v", err)
		}
		cfg.ReuseTeaAuth = true
		rm, err := cl.Resolve("")
		if err != nil {
			t.Fatal(err)
		}
		if rm.APIKey != "tea-anth-secret" {
			t.Fatalf("expected opt-in tea auth key, got %q", rm.APIKey)
		}
	})
}

func TestResolveNoModel(t *testing.T) {
	cfg := config.Default(t.TempDir())
	cl := &Client{Cfg: func() *config.Config { return cfg }}
	if _, err := cl.Resolve(""); !errors.Is(err, ErrNoModel) {
		t.Fatalf("expected ErrNoModel, got %v", err)
	}
	if cl.ConfiguredModel() != "" {
		t.Fatalf("expected empty ConfiguredModel, got %q", cl.ConfiguredModel())
	}
}
