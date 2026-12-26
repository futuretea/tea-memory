package memory

import (
	"encoding/json"
	"strings"
)

// extractJSONSpans scans s for balanced top-level JSON values starting with open
// ('[' or '{') and matching close (']' or '}'), respecting string escapes.
func extractJSONSpans(s string, open, close byte) []string {
	var spans []string
	for i := 0; i < len(s); i++ {
		if s[i] != open {
			continue
		}
		depth := 0
		inStr := false
		escaped := false
		for j := i; j < len(s); j++ {
			ch := s[j]
			if inStr {
				if escaped {
					escaped = false
					continue
				}
				if ch == '\\' {
					escaped = true
				} else if ch == '"' {
					inStr = false
				}
				continue
			}
			switch ch {
			case '"':
				inStr = true
			case open:
				depth++
			case close:
				depth--
				if depth == 0 {
					spans = append(spans, s[i:j+1])
					i = j
					goto next
				}
			}
		}
	next:
	}
	return spans
}

func extractFencedBlocks(s string) []string {
	parts := strings.Split(s, "```")
	var blocks []string
	for i := 1; i < len(parts); i += 2 {
		b := parts[i]
		if nl := strings.IndexByte(b, '\n'); nl >= 0 {
			header := strings.TrimSpace(b[:nl])
			if header == "" || strings.EqualFold(header, "json") {
				b = b[nl+1:]
			}
		}
		if t := strings.TrimSpace(b); t != "" {
			blocks = append(blocks, t)
		}
	}
	return blocks
}

func parseExtractionOps(raw string) []memoryOp {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil
	}
	// Prefer fenced JSON blocks first so surrounding prose annotations (e.g. "[1]") cannot shadow the payload.
	candidates := append(extractFencedBlocks(trimmed), trimmed)
	for _, src := range candidates {
		for _, span := range extractJSONSpans(src, '[', ']') {
			var items []any
			if err := json.Unmarshal([]byte(span), &items); err != nil {
				continue
			}
			if ops := decodeOpItems(items); len(ops) > 0 {
				return ops
			}
			if isExplicitNoMemoryArray(items) {
				return nil
			}
		}
	}
	// Accept a single valid JSON object only when it explicitly carries an operation schema.
	for _, src := range candidates {
		for _, span := range extractJSONSpans(src, '{', '}') {
			var obj map[string]any
			if err := json.Unmarshal([]byte(span), &obj); err != nil {
				continue
			}
			if _, hasOp := obj["operation"]; hasOp {
				return decodeOpItems([]any{obj})
			}
		}
	}
	return nil
}

func isExplicitNoMemoryArray(items []any) bool {
	if len(items) == 0 {
		return true
	}
	for _, it := range items {
		if s, ok := it.(string); ok && strings.TrimSpace(s) == "NO_MEMORY" {
			return true
		}
	}
	return false
}

func decodeOpItems(items []any) []memoryOp {
	var out []memoryOp
	for _, it := range items {
		switch v := it.(type) {
		case string:
			if s := strings.TrimSpace(v); s != "" && s != "NO_MEMORY" {
				out = append(out, memoryOp{Operation: "add", Content: s, Durability: "permanent"})
			}
		case map[string]any:
			content, _ := v["content"].(string)
			content = strings.TrimSpace(content)
			if content == "" || content == "NO_MEMORY" {
				continue
			}
			op := memoryOp{Operation: "add", Content: content, Durability: "permanent"}
			if s, _ := v["operation"].(string); s == "delete" {
				op.Operation = "delete"
			}
			if s, _ := v["durability"].(string); s == "temporary" {
				op.Durability = "temporary"
			}
			out = append(out, op)
		}
	}
	return out
}

func isDuplicateVerdict(raw string) bool {
	for _, src := range append(extractFencedBlocks(raw), raw) {
		for _, span := range extractJSONSpans(src, '{', '}') {
			var obj struct {
				IsDuplicate *bool `json:"isDuplicate"`
			}
			if err := json.Unmarshal([]byte(span), &obj); err == nil && obj.IsDuplicate != nil {
				return *obj.IsDuplicate
			}
		}
	}
	return false
}

func parseIntArray(raw string) []int {
	for _, src := range append(extractFencedBlocks(raw), raw) {
		for _, span := range extractJSONSpans(src, '[', ']') {
			var ids []int
			if err := json.Unmarshal([]byte(span), &ids); err == nil {
				return ids
			}
		}
	}
	return nil
}

func parseStringArray(raw string) []string {
	for _, src := range append(extractFencedBlocks(raw), raw) {
		for _, span := range extractJSONSpans(src, '[', ']') {
			var ids []string
			if err := json.Unmarshal([]byte(span), &ids); err == nil {
				return ids
			}
		}
	}
	return nil
}
