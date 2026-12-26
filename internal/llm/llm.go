package llm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/redact"
)

// ErrNoModel indicates no LLM model or provider credentials are configured.
var ErrNoModel = errors.New("no LLM model configured")

const (
	defaultTimeout  = 30 * time.Second
	maxResponseSize = 4 << 20
	maxErrorSnippet = 240
)

// Request specifies one single-turn completion call.
type Request struct {
	System      string
	Prompt      string
	Temperature *float64
	MaxTokens   int
	Model       string // optional "provider:model" override; defaults to cfg.Memory.LLMModel
}

// Usage reports token counts returned by the provider when available.
type Usage struct {
	InputTokens  int `json:"inputTokens"`
	OutputTokens int `json:"outputTokens"`
}

// Response holds the assistant text and usage stats from a completion call.
type Response struct {
	Text  string
	Model string
	Usage Usage
}

// ResolvedModel describes the concrete provider endpoint and credentials for an LLM call.
type ResolvedModel struct {
	ProviderID string
	Type       string // openai | anthropic | google
	Model      string
	BaseURL    string
	APIKey     string
}

// Client routes completion requests to configured OpenAI, Anthropic, Google, or
// OpenAI-compatible custom providers. All outbound prompt text is redacted first.
type Client struct {
	Cfg        func() *config.Config
	HTTPClient *http.Client
}

// ConfiguredModel returns the active "provider:model" string or "" if none is configured.
func (c *Client) ConfiguredModel() string {
	p, err := c.Resolve("")
	if err != nil || p == nil {
		return ""
	}
	return p.ProviderID + ":" + p.Model
}

// Resolve selects the concrete provider, endpoint, and API key for overrideModel
// (or cfg.Memory.LLMModel when overrideModel is empty).
func (c *Client) Resolve(overrideModel string) (*ResolvedModel, error) {
	if c == nil || c.Cfg == nil {
		return nil, ErrNoModel
	}
	cfg := c.Cfg()
	if cfg == nil {
		return nil, ErrNoModel
	}
	spec := strings.TrimSpace(overrideModel)
	if spec == "" {
		spec = strings.TrimSpace(cfg.Memory.LLMModel)
	}
	if spec == "" || strings.EqualFold(spec, "disabled") || strings.EqualFold(spec, "none") {
		return nil, ErrNoModel
	}
	pid, model, ok := parseModelSpec(spec)
	if !ok {
		return nil, fmt.Errorf("invalid LLM model %q (expected provider:model)", spec)
	}
	return resolveProvider(cfg, pid, model)
}

// Complete redacts outbound prompts and executes one text completion request.
func (c *Client) Complete(ctx context.Context, req Request) (*Response, error) {
	p, err := c.Resolve(req.Model)
	if err != nil {
		return nil, err
	}
	// Security invariant: redact secrets/PEM keys before outbound API transmission.
	safeSystem := redact.Text(req.System)
	safePrompt := redact.Text(req.Prompt)

	client := c.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: defaultTimeout}
	}
	switch p.Type {
	case "anthropic":
		return callAnthropic(ctx, client, p, safeSystem, safePrompt, req)
	case "google":
		return callGoogle(ctx, client, p, safeSystem, safePrompt, req)
	default:
		return callOpenAI(ctx, client, p, safeSystem, safePrompt, req)
	}
}

func parseModelSpec(spec string) (providerID, modelID string, ok bool) {
	pid, mid, found := strings.Cut(strings.TrimSpace(spec), ":")
	pid, mid = strings.TrimSpace(pid), strings.TrimSpace(mid)
	if !found || pid == "" || mid == "" {
		return "", "", false
	}
	return pid, mid, true
}

func lookupProviderConfig(cfg *config.Config, pid, low string) (config.ProviderConfig, bool) {
	if pc, ok := cfg.Memory.Providers[pid]; ok {
		return pc, true
	}
	if low != pid {
		if pc, ok := cfg.Memory.Providers[low]; ok {
			return pc, true
		}
	}
	return config.ProviderConfig{}, false
}

func resolveProvider(cfg *config.Config, pid, model string) (*ResolvedModel, error) {
	low := strings.ToLower(pid)
	pc, hasCfg := lookupProviderConfig(cfg, pid, low)
	if hasCfg && !pc.Enabled {
		return nil, fmt.Errorf("%w: provider %q is disabled", ErrNoModel, pid)
	}

	kind := strings.ToLower(strings.TrimSpace(pc.Type))
	if kind == "" {
		switch low {
		case "anthropic", "claude":
			kind = "anthropic"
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
	if baseURL == "" {
		switch {
		case low == "openai" && strings.TrimSpace(os.Getenv("OPENAI_BASE_URL")) != "":
			baseURL = strings.TrimRight(strings.TrimSpace(os.Getenv("OPENAI_BASE_URL")), "/")
		case kind == "anthropic":
			baseURL = "https://api.anthropic.com/v1"
		case kind == "google":
			baseURL = "https://generativelanguage.googleapis.com/v1beta"
		default:
			baseURL = "https://api.openai.com/v1"
		}
	}

	// Security invariant: never fall back by wire-format kind to built-in env vars or
	// ~/.tea/auth.json keys for arbitrary custom/local providers, or their credentials
	// could leak to unrelated custom endpoints.
	key := strings.TrimSpace(pc.APIKey)
	if key == "" {
		key = canonicalEnvKey(low)
	}
	if key == "" && cfg.ReuseTeaAuth {
		key = resolveTeaAuthForProvider(cfg, low)
	}
	if key == "" && !isLoopbackURL(baseURL) {
		return nil, fmt.Errorf("%w: missing API key for provider %q", ErrNoModel, pid)
	}

	return &ResolvedModel{
		ProviderID: pid,
		Type:       kind,
		Model:      model,
		BaseURL:    baseURL,
		APIKey:     key,
	}, nil
}

// canonicalEnvKey returns env credentials ONLY for canonical built-in provider IDs.
func canonicalEnvKey(low string) string {
	switch low {
	case "openai":
		return strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
	case "anthropic", "claude":
		return strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY"))
	case "google", "gemini":
		if k := strings.TrimSpace(os.Getenv("GOOGLE_API_KEY")); k != "" {
			return k
		}
		return strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
	default:
		return ""
	}
}

// resolveTeaAuthForProvider reads ~/.tea/auth.json strictly for exact provider ID or
// official built-in aliases (claude->anthropic, gemini->google), never across arbitrary custom providers.
func resolveTeaAuthForProvider(cfg *config.Config, low string) string {
	if k, ok := cfg.ResolveTeaAuthKey(low); ok {
		return k
	}
	switch low {
	case "claude":
		if k, ok := cfg.ResolveTeaAuthKey("anthropic"); ok {
			return k
		}
	case "gemini":
		if k, ok := cfg.ResolveTeaAuthKey("google"); ok {
			return k
		}
	}
	return ""
}

func isLoopbackURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	h := strings.ToLower(u.Hostname())
	return h == "127.0.0.1" || h == "localhost" || h == "::1"
}
