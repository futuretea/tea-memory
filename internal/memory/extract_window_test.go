package memory

import (
	"context"
	"strings"
	"testing"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/llm"
)

func TestExtractKeepsCurrentRequestAndFinalAnswer(t *testing.T) {
	const request = "Always draw diagrams in Mermaid.\nUse Chinese labels."
	const answer = "The diagram is ready."
	for _, tc := range []struct {
		name string
		auto bool
		tail []TurnMessage
	}{
		{name: "manual with progress", tail: []TurnMessage{
			{Role: "assistant", Content: "Checking syntax"},
			{Role: "assistant", Content: "Checking labels"},
			{Role: "assistant", Content: "Rendering"},
			{Role: "assistant", Content: answer},
		}},
		{name: "summary and empty text after the answer", tail: []TurnMessage{
			{Role: "assistant", Content: "Checking syntax"},
			{Role: "assistant", Content: answer},
			{Role: "assistant", Content: "Not the reply", Summary: true},
			{Role: "assistant", Content: "  "},
		}},
		{name: "automatic with trailing tool events", auto: true, tail: []TurnMessage{
			{Role: "assistant", Content: answer},
			{Role: "tool", Content: "event one"},
			{Role: "tool", Content: "event two"},
			{Role: "tool", Content: "event three"},
			{Role: "tool", Content: "event four"},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config.Default(t.TempDir())
			svc := NewService(openTestDB(t), func() *config.Config { return cfg }, nil)
			defer svc.Close()
			model := &fakeLLM{model: "test:extract", fn: func(context.Context, llm.Request) (*llm.Response, error) {
				return &llm.Response{Text: `[{"operation":"add","content":"Prefers Mermaid diagrams"}]`}, nil
			}}
			svc.LLM = model
			messages := []TurnMessage{
				{Role: "user", ID: "old", Content: "Unrelated old request", SentAt: "2026-05-01T08:00:00Z"},
				{Role: "assistant", Content: "Unrelated old reply"},
				{Role: "user", ID: "current", Content: request, SentAt: "2026-05-02T09:00:00Z", TimeZone: "UTC"},
			}
			res, err := svc.Extract(t.Context(), ExtractRequest{Auto: tc.auto, Messages: append(messages, tc.tail...)})
			if err != nil {
				t.Fatal(err)
			}
			if len(model.calls) == 0 {
				t.Fatalf("no model request: %+v", res)
			}
			prompt := model.calls[0].Prompt
			userAt, answerAt := strings.Index(prompt, "user: "+request), strings.Index(prompt, "assistant: "+answer)
			if userAt < 0 || answerAt <= userAt {
				t.Errorf("missing current request or final answer in order: %q", prompt)
			}
			if strings.Contains(prompt, "Unrelated old") || strings.Count(prompt, "\n\n") > 4 {
				t.Errorf("expected at most four recent messages, got %q", prompt)
			}
			if len(res.Created) != 1 {
				t.Fatalf("expected one memory, got %+v", res)
			}
			stored, err := svc.Get(t.Context(), res.Created[0].ID)
			if err != nil {
				t.Fatal(err)
			}
			if anchors := stored.Metadata.OriginAnchors; len(anchors) != 1 || anchors[0].MessageID != "current" {
				t.Errorf("wrong source for extracted memory: %+v", anchors)
			}
		})
	}
}

func TestExtractPreservesRecentConversationWhenExchangeFits(t *testing.T) {
	cfg := config.Default(t.TempDir())
	svc := NewService(openTestDB(t), func() *config.Config { return cfg }, nil)
	defer svc.Close()
	model := &fakeLLM{model: "test:extract", fn: func(context.Context, llm.Request) (*llm.Response, error) {
		return &llm.Response{Text: `["NO_MEMORY"]`}, nil
	}}
	svc.LLM = model
	_, err := svc.Extract(t.Context(), ExtractRequest{Messages: []TurnMessage{
		{Role: "assistant", Content: "Out of scope"},
		{Role: "user", Content: "Draw a sequence diagram."},
		{Role: "assistant", Content: "Use Mermaid?"},
		{Role: "user", Content: "Yes, always."},
		{Role: "assistant", Content: "Understood."},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(model.calls) == 0 {
		t.Fatal("missing extraction request")
	}
	prompt := model.calls[0].Prompt
	const exchange = "user: Draw a sequence diagram.\n\nassistant: Use Mermaid?\n\nuser: Yes, always.\n\nassistant: Understood."
	if strings.Contains(prompt, "Out of scope") || !strings.Contains(prompt, exchange) {
		t.Fatalf("expected the last two exchanges in order: %q", prompt)
	}
}
