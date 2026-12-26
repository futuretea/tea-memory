package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestValidateLoopbackAddr(t *testing.T) {
	for _, ok := range []string{"127.0.0.1:23101", "127.0.0.1:0", "[::1]:23101", "localhost:23101"} {
		if err := ValidateLoopbackAddr(ok); err != nil {
			t.Fatalf("expected %q valid, got %v", ok, err)
		}
	}
	for _, bad := range []string{"0.0.0.0:23101", ":23101", "192.168.1.5:23101", "example.com:23101"} {
		if err := ValidateLoopbackAddr(bad); err == nil {
			t.Fatalf("expected %q rejected", bad)
		}
	}
}

func TestReuseTeaAuthIsOptIn(t *testing.T) {
	dir := t.TempDir()
	teaHome := t.TempDir()
	authJSON := `{"openai": {"type": "api_key", "key": "test-optin-key-value"}}`
	if err := os.WriteFile(filepath.Join(teaHome, "auth.json"), []byte(authJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := Default(dir)
	cfg.TeaHome = teaHome
	if key, ok := cfg.ResolveTeaAuthKey("openai"); ok || key != "" {
		t.Fatalf("expected opt-in default false to block reading auth.json, got %q", key)
	}

	cfg.ReuseTeaAuth = true
	key, ok := cfg.ResolveTeaAuthKey("openai")
	if !ok || key != "test-optin-key-value" {
		t.Fatalf("expected opt-in key, got (%q, %v)", key, ok)
	}
}

func TestLoadFileIgnoresTransientEnvAndLiveReloads(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("TEA_MEMORY_REUSE_TEA_AUTH", "1")

	fileCfg, err := LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if fileCfg.ReuseTeaAuth {
		t.Fatal("LoadFile must not apply transient env override TEA_MEMORY_REUSE_TEA_AUTH")
	}

	live, err := NewLive(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !live.Get().ReuseTeaAuth {
		t.Fatal("Live.Get should still respect active env override")
	}

	fileCfg.Memory.EmbeddingModel = "disabled"
	if err := Save(fileCfg); err != nil {
		t.Fatal(err)
	}
	if got := live.Get().Memory.EmbeddingModel; got != "disabled" {
		t.Fatalf("expected Live.Get to reload updated config.json, got %q", got)
	}
}

func TestSaveLoadAndSanitize(t *testing.T) {
	dir := t.TempDir()
	cfg := Default(dir)
	cfg.Memory.Providers["openai"] = ProviderConfig{
		Type:    "openai",
		APIKey:  "secret-should-not-appear",
		Enabled: true,
	}
	if err := Save(cfg); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Memory.Providers["openai"].APIKey != "secret-should-not-appear" {
		t.Fatalf("roundtrip provider key mismatch")
	}
	san := loaded.SanitizedMap()
	mem := san["memory"].(map[string]any)
	provs := mem["providers"].(map[string]any)
	op := provs["openai"].(map[string]any)
	if _, leaked := op["apiKey"]; leaked {
		t.Fatalf("SanitizedMap leaked apiKey")
	}
	if op["hasApiKey"] != true {
		t.Fatalf("expected hasApiKey=true")
	}
}

func TestQueryRewriteDefaultsBackwardCompatAndEnvOverrides(t *testing.T) {
	dir := t.TempDir()
	def := Default(dir)
	if def.Memory.QueryRewriting {
		t.Fatal("expected default memory.queryRewriting=false")
	}
	if def.Memory.RewriteModel != "" {
		t.Fatalf("expected default memory.rewriteModel empty, got %q", def.Memory.RewriteModel)
	}
	if def.Memory.RewriteTimeoutMs != DefaultRewriteTimeoutMs {
		t.Fatalf("expected default memory.rewriteTimeoutMs=%d, got %d", DefaultRewriteTimeoutMs, def.Memory.RewriteTimeoutMs)
	}

	// Existing user config.json with queryRewriting=true and no rewriteModel/rewriteTimeoutMs must stay enabled.
	legacyJSON := `{"memory":{"queryRewriting":true,"llmModel":"openai:gpt-4o"}}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(legacyJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !loaded.Memory.QueryRewriting || loaded.Memory.LLMModel != "openai:gpt-4o" ||
		loaded.Memory.RewriteModel != "" || loaded.Memory.RewriteTimeoutMs != DefaultRewriteTimeoutMs {
		t.Fatalf("unexpected legacy config load: %+v", loaded.Memory)
	}

	// Out-of-range rewriteTimeoutMs values clamp to [MinRewriteTimeoutMs, MaxRewriteTimeoutMs].
	for _, tc := range []struct {
		raw  string
		want int
	}{
		{`{"memory":{"rewriteTimeoutMs":0}}`, DefaultRewriteTimeoutMs},
		{`{"memory":{"rewriteTimeoutMs":-50}}`, DefaultRewriteTimeoutMs},
		{`{"memory":{"rewriteTimeoutMs":20}}`, MinRewriteTimeoutMs},
		{`{"memory":{"rewriteTimeoutMs":999999}}`, MaxRewriteTimeoutMs},
		{`{"memory":{"rewriteModel":"  openai:gpt-4o-mini  ","rewriteTimeoutMs":4500}}`, 4500},
	} {
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.raw), 0o600); err != nil {
			t.Fatal(err)
		}
		c, err := LoadFile(dir)
		if err != nil {
			t.Fatalf("LoadFile(%s): %v", tc.raw, err)
		}
		if c.Memory.RewriteTimeoutMs != tc.want {
			t.Fatalf("LoadFile(%s): rewriteTimeoutMs=%d want %d", tc.raw, c.Memory.RewriteTimeoutMs, tc.want)
		}
		if tc.want == 4500 && c.Memory.RewriteModel != "openai:gpt-4o-mini" {
			t.Fatalf("expected trimmed rewriteModel, got %q", c.Memory.RewriteModel)
		}
	}

	// Env overrides apply to Load() without leaking into LoadFile(); SanitizedMap exposes both fields.
	t.Setenv("TEA_MEMORY_REWRITE_MODEL", "google:gemini-2.5-flash")
	t.Setenv("TEA_MEMORY_REWRITE_TIMEOUT_MS", "5500")
	fileOnly, err := LoadFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if fileOnly.Memory.RewriteModel != "openai:gpt-4o-mini" || fileOnly.Memory.RewriteTimeoutMs != 4500 {
		t.Fatalf("LoadFile must ignore env overrides, got %+v", fileOnly.Memory)
	}
	withEnv, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if withEnv.Memory.RewriteModel != "google:gemini-2.5-flash" || withEnv.Memory.RewriteTimeoutMs != 5500 {
		t.Fatalf("Load must apply env overrides, got %+v", withEnv.Memory)
	}
	memMap := withEnv.SanitizedMap()["memory"].(map[string]any)
	if memMap["rewriteModel"] != "google:gemini-2.5-flash" || memMap["rewriteTimeoutMs"] != 5500 {
		t.Fatalf("SanitizedMap missing rewrite fields: %+v", memMap)
	}
}
