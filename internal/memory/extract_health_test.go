package memory

import (
	"context"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/llm"
)

func TestExtractHealthTracksRedactedFailuresClearsOnSuccessAndModelSwitch(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	cfg := config.Default(t.TempDir())

	flakyLLM := &fakeLLM{
		model: "openai:gpt-4o-mini",
		fn: func(_ context.Context, _ llm.Request) (*llm.Response, error) {
			return nil, errors.New("upstream 401 \x1b[31munauthorized\x1b[0m: Bearer tok_supersecret_never_show_1234567890")
		},
	}
	svc := NewService(db, func() *config.Config { return cfg }, &fakeEmbedder{err: embeddings.ErrNoProvider})
	defer svc.Close()
	svc.LLM = flakyLLM

	turns := []TurnMessage{
		{Role: "user", Content: "I prefer Go CLIs"},
		{Role: "assistant", Content: "Noted"},
	}

	// 1. Healthy initially -> ExtractHealth is nil.
	st, err := svc.Status(ctx)
	if err != nil || st.ExtractHealth != nil {
		t.Fatalf("expected nil ExtractHealth initially, got %+v err=%v", st, err)
	}

	// 2. Two consecutive real LLM failures increment counter and redact secrets.
	if _, err := svc.Extract(ctx, ExtractRequest{Messages: turns}); err == nil {
		t.Fatal("expected first Extract failure")
	}
	if _, err := svc.Extract(ctx, ExtractRequest{Messages: turns}); err == nil {
		t.Fatal("expected second Extract failure")
	}
	st, err = svc.Status(ctx)
	if err != nil || st.ExtractHealth == nil {
		t.Fatalf("expected ExtractHealth populated after failures, got %+v err=%v", st, err)
	}
	if st.ExtractHealth.ConsecutiveErrors != 2 || st.ExtractHealth.Model != "openai:gpt-4o-mini" {
		t.Fatalf("unexpected ExtractHealth: %+v", st.ExtractHealth)
	}
	if strings.Contains(st.ExtractHealth.LastError, "tok_supersecret") {
		t.Fatalf("ExtractHealth leaked unredacted token: %q", st.ExtractHealth.LastError)
	}
	if strings.ContainsRune(st.ExtractHealth.LastError, '\x1b') {
		t.Fatalf("ExtractHealth retained ANSI control escape: %q", st.ExtractHealth.LastError)
	}

	// 3. Switching configured LLM model hides stale failure from old model.
	flakyLLM.model = "anthropic:claude-haiku"
	st, err = svc.Status(ctx)
	if err != nil || st.ExtractHealth != nil {
		t.Fatalf("expected stale failure hidden after model switch, got %+v err=%v", st, err)
	}
	flakyLLM.model = "openai:gpt-4o-mini"

	// 4. Caller context.Canceled and llm.ErrNoModel must not increment consecutive failures.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	flakyLLM.fn = func(c context.Context, _ llm.Request) (*llm.Response, error) {
		return nil, c.Err()
	}
	_, _ = svc.Extract(cctx, ExtractRequest{Messages: turns})
	flakyLLM.fn = func(_ context.Context, _ llm.Request) (*llm.Response, error) {
		return nil, llm.ErrNoModel
	}
	_, _ = svc.Extract(ctx, ExtractRequest{Messages: turns})
	st, _ = svc.Status(ctx)
	if st.ExtractHealth == nil || st.ExtractHealth.ConsecutiveErrors != 2 {
		t.Fatalf("context.Canceled and llm.ErrNoModel should not increment failure streak, got %+v", st.ExtractHealth)
	}

	// 5. Upstream context.DeadlineExceeded DOES count as a real failure, and long UTF-8 errors truncate safely.
	flakyLLM.fn = func(_ context.Context, _ llm.Request) (*llm.Response, error) {
		return nil, context.DeadlineExceeded
	}
	if _, err := svc.Extract(ctx, ExtractRequest{Messages: turns}); err == nil {
		t.Fatal("expected DeadlineExceeded Extract failure")
	}
	st, _ = svc.Status(ctx)
	if st.ExtractHealth == nil || st.ExtractHealth.ConsecutiveErrors != 3 {
		t.Fatalf("expected DeadlineExceeded to increment failure streak to 3, got %+v", st.ExtractHealth)
	}
	longUTF8 := sanitizeHealthError(strings.Repeat("上游接口超时失败", 40))
	if !utf8.ValidString(longUTF8) || !strings.HasSuffix(longUTF8, "...") || len(longUTF8) > maxExtractHealthErrBytes+3 {
		t.Fatalf("expected valid UTF-8 truncated error with ellipsis, got len=%d valid=%v %q", len(longUTF8), utf8.ValidString(longUTF8), longUTF8)
	}

	// 6. One successful extraction clears the failure streak completely.
	flakyLLM.fn = func(_ context.Context, _ llm.Request) (*llm.Response, error) {
		return &llm.Response{Text: `[]`}, nil
	}
	if _, err := svc.Extract(ctx, ExtractRequest{Messages: turns}); err != nil {
		t.Fatalf("expected successful Extract, got %v", err)
	}
	st, err = svc.Status(ctx)
	if err != nil || st.ExtractHealth != nil {
		t.Fatalf("expected ExtractHealth cleared after recovery, got %+v err=%v", st, err)
	}
}
