package memory

import (
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/futuretea/tea-memory/internal/redact"
)

const maxExtractHealthErrBytes = 240

// ExtractHealth reports recent consecutive LLM failure state for background
// turn extraction. It is omitted from ServiceStatus while extraction is healthy.
type ExtractHealth struct {
	Model             string `json:"model,omitempty"`
	LastError         string `json:"lastError,omitempty"`
	LastFailedAt      string `json:"lastFailedAt,omitempty"`
	ConsecutiveErrors int    `json:"consecutiveErrors"`
}

type extractHealthState struct {
	mu                sync.Mutex
	model             string
	lastError         string
	lastFailedAt      string
	consecutiveErrors int
}

func (h *extractHealthState) recordSuccess() {
	h.mu.Lock()
	h.model = ""
	h.lastError = ""
	h.lastFailedAt = ""
	h.consecutiveErrors = 0
	h.mu.Unlock()
}

func (h *extractHealthState) recordFailure(model string, err error) {
	if err == nil {
		return
	}
	msg := sanitizeHealthError(redact.Text(err.Error()))
	h.mu.Lock()
	if h.model != model {
		h.consecutiveErrors = 0
	}
	h.model = model
	h.lastError = msg
	h.lastFailedAt = time.Now().UTC().Format(time.RFC3339)
	h.consecutiveErrors++
	h.mu.Unlock()
}

func (h *extractHealthState) snapshot(activeLLMModel string) *ExtractHealth {
	if strings.TrimSpace(activeLLMModel) == "" {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.consecutiveErrors == 0 || h.model != activeLLMModel {
		return nil
	}
	return &ExtractHealth{
		Model:             h.model,
		LastError:         h.lastError,
		LastFailedAt:      h.lastFailedAt,
		ConsecutiveErrors: h.consecutiveErrors,
	}
}

func sanitizeHealthError(raw string) string {
	cleaned := strings.Map(func(r rune) rune {
		if unicode.IsControl(r) || (r >= 0x202a && r <= 0x202e) || (r >= 0x2066 && r <= 0x2069) {
			return ' '
		}
		return r
	}, raw)
	s := strings.Join(strings.Fields(cleaned), " ")
	if len(s) <= maxExtractHealthErrBytes {
		return s
	}
	// Truncate cleanly on a UTF-8 rune boundary.
	cut := maxExtractHealthErrBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "..."
}
