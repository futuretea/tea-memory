package embeddings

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

func TestOpenAIEmbedRedactsOutboundSecrets(t *testing.T) {
	var seenInput string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Input string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenInput = body.Input
		_, _ = w.Write([]byte(`{"data":[{"embedding":[0.25,0.5,0.75]}]}`))
	}))
	defer srv.Close()

	cfg := config.Default(t.TempDir())
	cfg.Memory.EmbeddingModel = "openai:text-embedding-3-small"
	cfg.Memory.Providers["openai"] = config.ProviderConfig{
		Type:    "openai",
		APIKey:  "test-api-key",
		BaseURL: srv.URL,
		Enabled: true,
	}

	client := &Client{
		Cfg:        func() *config.Config { return cfg },
		HTTPClient: srv.Client(),
	}
	vec, model, err := client.Embed(context.Background(), "use token sk-proj-abcdefghijklmnopqrstuvwxyz123456")
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if model != "openai:text-embedding-3-small" {
		t.Fatalf("model = %q", model)
	}
	if len(vec) != 3 || vec[0] != 0.25 {
		t.Fatalf("unexpected vec: %v", vec)
	}
	if strings.Contains(seenInput, "sk-proj-") {
		t.Fatalf("outbound embedding input leaked secret: %q", seenInput)
	}
}

func TestGoogleEmbedUsesHeaderNotQueryKey(t *testing.T) {
	var seenHeader, seenQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenHeader = r.Header.Get("x-goog-api-key")
		seenQuery = r.URL.RawQuery
		_, _ = w.Write([]byte(`{"embedding":{"values":[1.0,0.0]}}`))
	}))
	defer srv.Close()

	cfg := config.Default(t.TempDir())
	cfg.Memory.EmbeddingModel = "google:text-embedding-004"
	cfg.Memory.Providers["google"] = config.ProviderConfig{
		Type:    "google",
		APIKey:  "g-test-key",
		BaseURL: srv.URL,
		Enabled: true,
	}

	client := &Client{
		Cfg:        func() *config.Config { return cfg },
		HTTPClient: srv.Client(),
	}
	vec, _, err := client.Embed(context.Background(), "hello")
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if len(vec) != 2 || seenHeader != "g-test-key" || seenQuery != "" {
		t.Fatalf("unexpected google request: header=%q query=%q vec=%v", seenHeader, seenQuery, vec)
	}
}

func TestNoProviderDisabled(t *testing.T) {
	cfg := config.Default(t.TempDir())
	cfg.Memory.EmbeddingModel = "disabled"
	client := &Client{Cfg: func() *config.Config { return cfg }}
	if _, _, err := client.Embed(context.Background(), "hello"); !errors.Is(err, ErrNoProvider) {
		t.Fatalf("expected ErrNoProvider, got %v", err)
	}
}

func TestEmbedProviderCredentialIsolationAndKeylessLoopback(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("TEA_HOME", "")
	t.Setenv("OPENAI_API_KEY", "env-openai-secret")
	t.Setenv("GOOGLE_API_KEY", "env-google-secret")

	teaDir := filepath.Join(home, ".tea")
	if err := os.MkdirAll(teaDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(teaDir, "auth.json"), []byte(`{"openai":{"key":"tea-openai-secret"},"google":{"key":"tea-google-secret"}}`), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Run("local ollama with openai type works keyless and never inherits OPENAI_API_KEY", func(t *testing.T) {
		cfg := config.Default(t.TempDir())
		cfg.ReuseTeaAuth = true
		cfg.Memory.EmbeddingModel = "ollama:nomic-embed-text"
		cfg.Memory.Providers["ollama"] = config.ProviderConfig{
			Type:    "openai",
			BaseURL: "http://127.0.0.1:11434/v1",
			Enabled: true,
		}
		client := &Client{Cfg: func() *config.Config { return cfg }}
		p, err := client.Resolve()
		if err != nil {
			t.Fatalf("expected keyless loopback ollama to resolve, got %v", err)
		}
		if p.APIKey != "" {
			t.Fatalf("custom local provider leaked API key: %q", p.APIKey)
		}
	})

	t.Run("remote custom google-typed proxy never inherits GOOGLE_API_KEY", func(t *testing.T) {
		cfg := config.Default(t.TempDir())
		cfg.ReuseTeaAuth = true
		cfg.Memory.EmbeddingModel = "myproxy:embed-1"
		cfg.Memory.Providers["myproxy"] = config.ProviderConfig{
			Type:    "google",
			BaseURL: "https://api.example.com/v1beta",
			Enabled: true,
		}
		client := &Client{Cfg: func() *config.Config { return cfg }}
		if _, err := client.Resolve(); !errors.Is(err, ErrNoProvider) {
			t.Fatalf("expected ErrNoProvider without explicit custom apiKey, got %v", err)
		}
	})

	t.Run("disabled built-in provider does not fall back to env key", func(t *testing.T) {
		cfg := config.Default(t.TempDir())
		cfg.Memory.EmbeddingModel = "openai:text-embedding-3-small"
		cfg.Memory.Providers["openai"] = config.ProviderConfig{
			Type:    "openai",
			APIKey:  "explicit-key",
			Enabled: false,
		}
		client := &Client{Cfg: func() *config.Config { return cfg }}
		if _, err := client.Resolve(); !errors.Is(err, ErrNoProvider) {
			t.Fatalf("expected disabled openai provider to return ErrNoProvider, got %v", err)
		}
	})
}
