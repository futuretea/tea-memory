package embeddings

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/localembed"
	"github.com/futuretea/tea-memory/internal/redact"
)

// ErrNoProvider indicates no local or remote embedding provider is configured.
var ErrNoProvider = errors.New("no embedding provider configured")

// ErrModelNotDownloaded re-exports localembed.ErrModelNotDownloaded so callers
// in internal/memory do not depend on internal/localembed directly.
var ErrModelNotDownloaded = localembed.ErrModelNotDownloaded

// Provider represents a resolved embedding backend.
type Provider struct {
	Type    string // local | openai | google | custom
	APIKey  string
	BaseURL string
	Model   string
}

// Client resolves providers from Config and computes embeddings.
type Client struct {
	Cfg          func() *config.Config
	Local        *localembed.Runner
	HTTPClient   *http.Client
	AutoDownload bool
}

// ParseModelSpec splits "provider:model" into (provider, model, true).
func ParseModelSpec(spec string) (string, string, bool) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return "", "", false
	}
	i := strings.IndexByte(spec, ':')
	if i <= 0 || i == len(spec)-1 {
		return "", "", false
	}
	return spec[:i], spec[i+1:], true
}

// Resolve selects the active embedding provider based on configuration and environment.
func (c *Client) Resolve() (*Provider, error) {
	cfg := c.cfg()
	if cfg == nil {
		return nil, ErrNoProvider
	}
	spec := strings.TrimSpace(cfg.Memory.EmbeddingModel)
	if spec == "none" || spec == "disabled" {
		return nil, ErrNoProvider
	}
	if pid, mid, ok := ParseModelSpec(spec); ok {
		if pid == "local" || pid == "__local__" {
			if c.Local == nil {
				return nil, ErrNoProvider
			}
			return &Provider{Type: "local", Model: mid}, nil
		}
		if _, configured := lookupProviderConfig(cfg, pid); configured {
			if p, found := resolveConfiguredProvider(cfg, pid, mid); found {
				return p, nil
			}
			return nil, ErrNoProvider
		}
		if p, found := resolveEnvProvider(cfg, pid, mid); found {
			return p, nil
		}
		return nil, ErrNoProvider
	}

	// Unqualified model name or empty: check explicit providers, env keys, then local fallback.
	if spec != "" {
		if _, ok := localembed.Resolve(spec); ok && c.Local != nil {
			return &Provider{Type: "local", Model: spec}, nil
		}
	}
	providerIDs := make([]string, 0, len(cfg.Memory.Providers))
	for id := range cfg.Memory.Providers {
		providerIDs = append(providerIDs, id)
	}
	sort.Strings(providerIDs)
	for _, wantType := range []string{"openai", "google", "custom"} {
		for _, id := range providerIDs {
			pc := cfg.Memory.Providers[id]
			if pc.Enabled && pc.Type == wantType {
				if p, ok := resolveConfiguredProvider(cfg, id, spec); ok {
					return p, nil
				}
			}
		}
	}
	if p, ok := resolveEnvProvider(cfg, "openai", spec); ok {
		return p, nil
	}
	if p, ok := resolveEnvProvider(cfg, "google", spec); ok {
		return p, nil
	}
	if c.Local != nil {
		return &Provider{Type: "local", Model: localembed.DefaultModelID}, nil
	}
	return nil, ErrNoProvider
}

func lookupProviderConfig(cfg *config.Config, id string) (config.ProviderConfig, bool) {
	if pc, ok := cfg.Memory.Providers[id]; ok {
		return pc, true
	}
	low := strings.ToLower(id)
	if low != id {
		if pc, ok := cfg.Memory.Providers[low]; ok {
			return pc, true
		}
	}
	return config.ProviderConfig{}, false
}

func resolveConfiguredProvider(cfg *config.Config, id, model string) (*Provider, bool) {
	pc, ok := lookupProviderConfig(cfg, id)
	if !ok || !pc.Enabled {
		return nil, false
	}
	low := strings.ToLower(id)
	kind := strings.ToLower(strings.TrimSpace(pc.Type))
	if kind == "" {
		switch low {
		case "google", "gemini":
			kind = "google"
		default:
			kind = "openai"
		}
	}
	if kind == "gemini" {
		kind = "google"
	}

	baseURL := strings.TrimRight(strings.TrimSpace(pc.BaseURL), "/")
	if baseURL == "" && low == "openai" {
		baseURL = strings.TrimRight(strings.TrimSpace(os.Getenv("OPENAI_BASE_URL")), "/")
	}

	// Security invariant: resolve built-in env vars and opt-in ~/.tea/auth.json strictly
	// for canonical provider IDs/aliases, never across custom/local providers by wire kind.
	apiKey := strings.TrimSpace(pc.APIKey)
	if apiKey == "" {
		apiKey = canonicalEmbedEnvKey(low)
	}
	if apiKey == "" && cfg.ReuseTeaAuth {
		apiKey = resolveTeaAuthForEmbedProvider(cfg, low)
	}
	if apiKey == "" && !isLoopbackURL(baseURL) {
		return nil, false
	}
	m := model
	if m == "" {
		if kind == "google" {
			m = "text-embedding-004"
		} else {
			m = "text-embedding-3-small"
		}
	}
	return &Provider{
		Type:    kind,
		APIKey:  apiKey,
		BaseURL: baseURL,
		Model:   m,
	}, true
}

func canonicalEmbedEnvKey(low string) string {
	switch low {
	case "openai":
		return strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
	case "google", "gemini":
		if k := strings.TrimSpace(os.Getenv("GOOGLE_API_KEY")); k != "" {
			return k
		}
		return strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
	default:
		return ""
	}
}

func resolveTeaAuthForEmbedProvider(cfg *config.Config, low string) string {
	if k, ok := cfg.ResolveTeaAuthKey(low); ok {
		return k
	}
	if low == "gemini" {
		if k, ok := cfg.ResolveTeaAuthKey("google"); ok {
			return k
		}
	}
	return ""
}

func isLoopbackURL(raw string) bool {
	if raw == "" {
		return false
	}
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	h := strings.ToLower(u.Hostname())
	return h == "127.0.0.1" || h == "localhost" || h == "::1"
}

func resolveEnvProvider(cfg *config.Config, pid, model string) (*Provider, bool) {
	low := strings.ToLower(pid)
	if pc, ok := lookupProviderConfig(cfg, low); ok && !pc.Enabled {
		return nil, false
	}
	switch low {
	case "openai":
		key := canonicalEmbedEnvKey("openai")
		if key == "" && cfg.ReuseTeaAuth {
			key = resolveTeaAuthForEmbedProvider(cfg, "openai")
		}
		if key == "" {
			return nil, false
		}
		m := model
		if m == "" {
			m = "text-embedding-3-small"
		}
		return &Provider{
			Type:    "openai",
			APIKey:  key,
			BaseURL: strings.TrimRight(strings.TrimSpace(os.Getenv("OPENAI_BASE_URL")), "/"),
			Model:   m,
		}, true
	case "google", "gemini":
		key := canonicalEmbedEnvKey(low)
		if key == "" && cfg.ReuseTeaAuth {
			key = resolveTeaAuthForEmbedProvider(cfg, low)
		}
		if key == "" {
			return nil, false
		}
		m := model
		if m == "" {
			m = "text-embedding-004"
		}
		return &Provider{Type: "google", APIKey: key, Model: m}, true
	}
	return nil, false
}

// Embed computes a vector for text using the resolved provider.
// Outbound remote payloads are always passed through redact.Text first.
func (c *Client) Embed(ctx context.Context, text string) ([]float32, string, error) {
	p, err := c.Resolve()
	if err != nil {
		return nil, "", err
	}
	vec, err := c.EmbedWith(ctx, p, text)
	if err != nil {
		return nil, "", err
	}
	return vec, p.Type + ":" + p.Model, nil
}

// EmbedWith computes a vector using an already resolved provider.
func (c *Client) EmbedWith(ctx context.Context, p *Provider, text string) ([]float32, error) {
	if p == nil {
		return nil, ErrNoProvider
	}
	if p.Type == "local" {
		if c.Local == nil {
			return nil, ErrNoProvider
		}
		return c.Local.Embed(ctx, p.Model, text, c.AutoDownload)
	}
	// Redact secrets before any outbound remote API request.
	safeText := redact.Text(text)
	switch p.Type {
	case "google":
		return c.embedGoogle(ctx, p, safeText)
	default:
		return c.embedOpenAI(ctx, p, safeText)
	}
}

func (c *Client) embedOpenAI(ctx context.Context, p *Provider, text string) ([]float32, error) {
	base := p.BaseURL
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	model := p.Model
	if model == "" {
		model = "text-embedding-3-small"
	}
	body, err := json.Marshal(map[string]any{"model": model, "input": text})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/embeddings", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.APIKey)
	}
	raw, err := c.doJSON(req)
	if err != nil {
		return nil, err
	}
	var resp struct {
		Data []struct {
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, fmt.Errorf("parse embedding response: %w", err)
	}
	if len(resp.Data) == 0 || len(resp.Data[0].Embedding) == 0 {
		return nil, errors.New("embedding response contained no vectors")
	}
	return toFloat32(resp.Data[0].Embedding)
}

func (c *Client) embedGoogle(ctx context.Context, p *Provider, text string) ([]float32, error) {
	base := p.BaseURL
	if base == "" {
		base = "https://generativelanguage.googleapis.com/v1beta"
	}
	model := p.Model
	if model == "" {
		model = "text-embedding-004"
	}
	payload := map[string]any{
		"model": "models/" + model,
		"content": map[string]any{
			"parts": []map[string]string{{"text": text}},
		},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/models/"+model+":embedContent", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("x-goog-api-key", p.APIKey)
	}
	raw, err := c.doJSON(req)
	if err != nil {
		return nil, err
	}
	var resp struct {
		Embedding struct {
			Values []float64 `json:"values"`
		} `json:"embedding"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, fmt.Errorf("parse google embedding response: %w", err)
	}
	if len(resp.Embedding.Values) == 0 {
		return nil, errors.New("google embedding response contained no vectors")
	}
	return toFloat32(resp.Embedding.Values)
}

func (c *Client) doJSON(req *http.Request) ([]byte, error) {
	hc := c.HTTPClient
	if hc == nil {
		hc = &http.Client{Timeout: 30 * time.Second}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("embedding API error: HTTP %d - %s", resp.StatusCode, strings.TrimSpace(redact.Text(string(raw))))
	}
	return raw, nil
}

func (c *Client) cfg() *config.Config {
	if c.Cfg == nil {
		return nil
	}
	return c.Cfg()
}

func toFloat32(in []float64) ([]float32, error) {
	out := make([]float32, len(in))
	for i, v := range in {
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v) > math.MaxFloat32 {
			return nil, errors.New("non-finite value in embedding vector")
		}
		out[i] = float32(v)
	}
	return out, nil
}
