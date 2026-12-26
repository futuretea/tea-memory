package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	DefaultListenAddr       = "127.0.0.1:23101"
	DefaultEmbeddingModel   = "local:all-MiniLM-L6-v2"
	DefaultRewriteTimeoutMs = 3000
	MinRewriteTimeoutMs     = 100
	MaxRewriteTimeoutMs     = 30000
)

// ProviderConfig defines one remote model provider for embeddings or LLM calls.
type ProviderConfig struct {
	Type    string `json:"type"` // openai | google | anthropic | custom
	APIKey  string `json:"apiKey,omitempty"`
	BaseURL string `json:"baseURL,omitempty"`
	Enabled bool   `json:"enabled"`
}

// SleepConfig holds memory sleep consolidation knobs.
type SleepConfig struct {
	Enabled                  bool    `json:"enabled"`
	DailyTime                string  `json:"dailyTime"`
	TemporaryTTLDays         int     `json:"temporaryTtlDays"`
	ArchiveRetentionDays     int     `json:"archiveRetentionDays"`
	SimilarityMergeThreshold float64 `json:"similarityMergeThreshold"`
	LLMMergeLow              float64 `json:"llmMergeLow"`
	LLMEnabled               bool    `json:"llmEnabled"`
	LLMBatchSize             int     `json:"llmBatchSize"`
	DedupAcrossUserIDs       bool    `json:"dedupAcrossUserIds"`
}

// MemoryConfig holds semantic memory behavior knobs.
type MemoryConfig struct {
	Enabled              bool                      `json:"enabled"`
	AutoRetrieve         bool                      `json:"autoRetrieve"`
	AutoSummarize        bool                      `json:"autoSummarize"`
	QueryRewriting       bool                      `json:"queryRewriting"`
	RewriteModel         string                    `json:"rewriteModel,omitempty"`
	RewriteTimeoutMs     int                       `json:"rewriteTimeoutMs,omitempty"`
	MaxRetrievedMemories int                       `json:"maxRetrievedMemories"`
	SimilarityThreshold  float64                   `json:"similarityThreshold"`
	EmbeddingModel       string                    `json:"embeddingModel"`
	LLMModel             string                    `json:"llmModel,omitempty"`
	Providers            map[string]ProviderConfig `json:"providers,omitempty"`
	Sleep                SleepConfig               `json:"sleep"`
}

// Config is the top-level tea-memory configuration stored in <DataDir>/config.json.
type Config struct {
	DataDir      string       `json:"-"`
	ListenAddr   string       `json:"listenAddr"`
	ReuseTeaAuth bool         `json:"reuseTeaAuth"`
	TeaHome      string       `json:"teaHome,omitempty"`
	Memory       MemoryConfig `json:"memory"`
}

// Default returns a safe baseline configuration.
func Default(dataDir string) *Config {
	return &Config{
		DataDir:      dataDir,
		ListenAddr:   DefaultListenAddr,
		ReuseTeaAuth: false, // Strictly opt-in per CONTRACT.md.
		Memory: MemoryConfig{
			Enabled:              true,
			AutoRetrieve:         true,
			AutoSummarize:        true,
			QueryRewriting:       false,
			RewriteTimeoutMs:     DefaultRewriteTimeoutMs,
			MaxRetrievedMemories: 5,
			SimilarityThreshold:  0.1,
			EmbeddingModel:       DefaultEmbeddingModel,
			Providers:            map[string]ProviderConfig{},
			Sleep: SleepConfig{
				Enabled:                  true,
				DailyTime:                "03:00",
				TemporaryTTLDays:         30,
				ArchiveRetentionDays:     30,
				SimilarityMergeThreshold: 0.95,
				LLMMergeLow:              0.75,
				LLMEnabled:               true,
				LLMBatchSize:             20,
				DedupAcrossUserIDs:       true,
			},
		},
	}
}

// ResolveDataDir resolves TEA_MEMORY_HOME or ~/.tea-memory.
func ResolveDataDir(override string) (string, error) {
	if s := strings.TrimSpace(override); s != "" {
		return filepath.Abs(s)
	}
	if env := strings.TrimSpace(os.Getenv("TEA_MEMORY_HOME")); env != "" {
		return filepath.Abs(env)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve user home: %w", err)
	}
	return filepath.Join(home, ".tea-memory"), nil
}

func (c *Config) ConfigPath() string     { return filepath.Join(c.DataDir, "config.json") }
func (c *Config) DBPath() string         { return filepath.Join(c.DataDir, "memory.db") }
func (c *Config) ModelsDir() string      { return filepath.Join(c.DataDir, "embedding-models") }
func (c *Config) DaemonMetaPath() string { return filepath.Join(c.DataDir, "daemon.json") }
func (c *Config) DaemonLockPath() string { return filepath.Join(c.DataDir, "daemon.lock") }

// LoadFile reads <dataDir>/config.json layered over defaults WITHOUT applying
// transient process environment overrides (used by `config set` so env vars
// are never accidentally persisted to disk).
func LoadFile(dataDirOverride string) (*Config, error) {
	dir, err := ResolveDataDir(dataDirOverride)
	if err != nil {
		return nil, err
	}
	cfg := Default(dir)
	raw, err := os.ReadFile(cfg.ConfigPath())
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("read config: %w", err)
	}
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, cfg); err != nil {
			return nil, fmt.Errorf("parse config %s: %w", cfg.ConfigPath(), err)
		}
	}
	cfg.DataDir = dir
	normalize(cfg)
	if err := ValidateLoopbackAddr(cfg.ListenAddr); err != nil {
		return nil, err
	}
	return cfg, nil
}

// Load reads <dataDir>/config.json layered over defaults and env overrides.
func Load(dataDirOverride string) (*Config, error) {
	cfg, err := LoadFile(dataDirOverride)
	if err != nil {
		return nil, err
	}
	applyEnvOverrides(cfg)
	normalize(cfg)
	if err := ValidateLoopbackAddr(cfg.ListenAddr); err != nil {
		return nil, err
	}
	return cfg, nil
}

// Live reloads config.json transparently whenever the file changes on disk.
type Live struct {
	dataDir string
	mu      sync.RWMutex
	cfg     *Config
	modTime time.Time
	size    int64
	exists  bool
}

// NewLive initializes a hot-reloading Config holder for long-running daemons.
func NewLive(dataDir string) (*Live, error) {
	cfg, err := Load(dataDir)
	if err != nil {
		return nil, err
	}
	l := &Live{dataDir: cfg.DataDir, cfg: cfg}
	if st, err := os.Stat(cfg.ConfigPath()); err == nil {
		l.modTime, l.size, l.exists = st.ModTime(), st.Size(), true
	}
	return l, nil
}

// Get returns the latest valid Config, reloading config.json if its stat changed.
func (l *Live) Get() *Config {
	cfgPath := filepath.Join(l.dataDir, "config.json")
	st, err := os.Stat(cfgPath)
	exists := err == nil
	var mod time.Time
	var sz int64
	if exists {
		mod, sz = st.ModTime(), st.Size()
	}

	l.mu.RLock()
	unchanged := l.exists == exists && (!exists || (l.modTime.Equal(mod) && l.size == sz))
	cur := l.cfg
	l.mu.RUnlock()
	if unchanged {
		return cur
	}

	reloaded, err := Load(l.dataDir)
	if err != nil {
		return cur
	}
	l.mu.Lock()
	l.cfg, l.exists, l.modTime, l.size = reloaded, exists, mod, sz
	l.mu.Unlock()
	return reloaded
}

func applyEnvOverrides(cfg *Config) {
	if v := strings.TrimSpace(os.Getenv("TEA_MEMORY_LISTEN")); v != "" {
		cfg.ListenAddr = v
	}
	if v := strings.TrimSpace(os.Getenv("TEA_MEMORY_REUSE_TEA_AUTH")); v != "" {
		cfg.ReuseTeaAuth = v == "1" || strings.EqualFold(v, "true")
	}
	if v := strings.TrimSpace(os.Getenv("TEA_MEMORY_EMBEDDING_MODEL")); v != "" {
		cfg.Memory.EmbeddingModel = v
	}
	if v := strings.TrimSpace(os.Getenv("TEA_MEMORY_LLM_MODEL")); v != "" {
		cfg.Memory.LLMModel = v
	}
	if v := strings.TrimSpace(os.Getenv("TEA_MEMORY_REWRITE_MODEL")); v != "" {
		cfg.Memory.RewriteModel = v
	}
	if v := strings.TrimSpace(os.Getenv("TEA_MEMORY_REWRITE_TIMEOUT_MS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.Memory.RewriteTimeoutMs = n
		}
	}
}

func normalize(cfg *Config) {
	if strings.TrimSpace(cfg.ListenAddr) == "" {
		cfg.ListenAddr = DefaultListenAddr
	}
	if cfg.Memory.Providers == nil {
		cfg.Memory.Providers = map[string]ProviderConfig{}
	}
	cfg.Memory.RewriteModel = strings.TrimSpace(cfg.Memory.RewriteModel)
	switch {
	case cfg.Memory.RewriteTimeoutMs <= 0:
		cfg.Memory.RewriteTimeoutMs = DefaultRewriteTimeoutMs
	case cfg.Memory.RewriteTimeoutMs < MinRewriteTimeoutMs:
		cfg.Memory.RewriteTimeoutMs = MinRewriteTimeoutMs
	case cfg.Memory.RewriteTimeoutMs > MaxRewriteTimeoutMs:
		cfg.Memory.RewriteTimeoutMs = MaxRewriteTimeoutMs
	}
	if cfg.Memory.MaxRetrievedMemories <= 0 {
		cfg.Memory.MaxRetrievedMemories = 5
	}
	if cfg.Memory.Sleep.DailyTime == "" {
		cfg.Memory.Sleep.DailyTime = "03:00"
	}
	if cfg.Memory.Sleep.TemporaryTTLDays <= 0 {
		cfg.Memory.Sleep.TemporaryTTLDays = 30
	}
	if cfg.Memory.Sleep.ArchiveRetentionDays <= 0 {
		cfg.Memory.Sleep.ArchiveRetentionDays = 30
	}
	if cfg.Memory.Sleep.LLMBatchSize <= 0 {
		cfg.Memory.Sleep.LLMBatchSize = 20
	}
}

// ValidateLoopbackAddr enforces the loopback-only daemon contract.
func ValidateLoopbackAddr(addr string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return fmt.Errorf("invalid listenAddr %q: %w", addr, err)
	}
	if host == "localhost" {
		return nil
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
		return fmt.Errorf("listenAddr %q must bind to loopback (127.0.0.1 or ::1)", addr)
	}
	return nil
}

// Save writes config atomically via a unique temp file with 0600 permissions.
func Save(cfg *Config) error {
	if err := ValidateLoopbackAddr(cfg.ListenAddr); err != nil {
		return err
	}
	if err := os.MkdirAll(cfg.DataDir, 0o700); err != nil {
		return fmt.Errorf("create data dir: %w", err)
	}
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	tmp, err := os.CreateTemp(cfg.DataDir, ".config-*.tmp")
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
	if _, err := tmp.Write(data); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpPath, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, cfg.ConfigPath()); err != nil {
		return err
	}
	cleanup = false
	return nil
}

// ResolveTeaAuthKey reads a provider API key from ~/.tea/auth.json ONLY when
// ReuseTeaAuth is explicitly enabled. Never modifies ~/.tea.
func (c *Config) ResolveTeaAuthKey(provider string) (string, bool) {
	if !c.ReuseTeaAuth {
		return "", false
	}
	teaHome := strings.TrimSpace(c.TeaHome)
	if teaHome == "" {
		teaHome = strings.TrimSpace(os.Getenv("TEA_HOME"))
	}
	if teaHome == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", false
		}
		teaHome = filepath.Join(home, ".tea")
	}
	raw, err := os.ReadFile(filepath.Join(teaHome, "auth.json"))
	if err != nil {
		return "", false
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		return "", false
	}
	entry, ok := doc[provider]
	if !ok {
		return "", false
	}
	switch v := entry.(type) {
	case string:
		if s := strings.TrimSpace(v); s != "" {
			return s, true
		}
	case map[string]any:
		for _, field := range []string{"key", "apiKey", "token"} {
			if s, ok := v[field].(string); ok && strings.TrimSpace(s) != "" {
				return strings.TrimSpace(s), true
			}
		}
	}
	return "", false
}

// SanitizedMap returns a JSON-safe config view with all API keys stripped.
func (c *Config) SanitizedMap() map[string]any {
	provs := map[string]any{}
	for id, p := range c.Memory.Providers {
		provs[id] = map[string]any{
			"type":      p.Type,
			"baseURL":   p.BaseURL,
			"enabled":   p.Enabled,
			"hasApiKey": strings.TrimSpace(p.APIKey) != "",
		}
	}
	return map[string]any{
		"dataDir":      c.DataDir,
		"listenAddr":   c.ListenAddr,
		"reuseTeaAuth": c.ReuseTeaAuth,
		"memory": map[string]any{
			"enabled":              c.Memory.Enabled,
			"autoRetrieve":         c.Memory.AutoRetrieve,
			"autoSummarize":        c.Memory.AutoSummarize,
			"queryRewriting":       c.Memory.QueryRewriting,
			"rewriteModel":         c.Memory.RewriteModel,
			"rewriteTimeoutMs":     c.Memory.RewriteTimeoutMs,
			"maxRetrievedMemories": c.Memory.MaxRetrievedMemories,
			"similarityThreshold":  c.Memory.SimilarityThreshold,
			"embeddingModel":       c.Memory.EmbeddingModel,
			"llmModel":             c.Memory.LLMModel,
			"providers":            provs,
			"sleep":                c.Memory.Sleep,
		},
	}
}
