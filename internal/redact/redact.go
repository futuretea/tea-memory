package redact

import (
	"regexp"
	"strings"
)

const Placeholder = "[REDACTED]"

var (
	// Multi-line PEM private key blocks (complete or truncated).
	pemBlockRE     = regexp.MustCompile(`(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----`)
	pemTruncatedRE = regexp.MustCompile(`(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*$`)

	// High-confidence provider and platform tokens.
	// Note: Bearer omits a trailing \b so base64 '=' padding at the end is fully matched.
	tokenPatterns = []*regexp.Regexp{
		regexp.MustCompile(`\bsk-(?:proj-|ant-[a-z0-9]+-)?[A-Za-z0-9_-]{20,}\b`),
		regexp.MustCompile(`\bAIza[0-9A-Za-z_-]{35}\b`),
		regexp.MustCompile(`\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b`),
		regexp.MustCompile(`\bgithub_pat_[A-Za-z0-9_]{22,}\b`),
		regexp.MustCompile(`\b(?:glpat|gldt|gloas)-[A-Za-z0-9_-]{20,}\b`),
		regexp.MustCompile(`\bAKIA[0-9A-Z]{16}\b`),
		regexp.MustCompile(`\bxox[baprs]-[0-9A-Za-z-]{10,}\b`),
		regexp.MustCompile(`(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{24,}`),
	}

	// Explicit key=value and JSON "key": "value" assignments with long non-placeholder secret values.
	assignRE = regexp.MustCompile(`(?i)(["']?\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|client[_-]?secret|password|passwd|auth[_-]?token)\b["']?\s*[:=]\s*["']?)([A-Za-z0-9._~+/=-]{16,})(["']?)`)
)

// Text redacts high-confidence secrets, API tokens, and PEM private keys
// before storage or outbound transmission. Multi-line PEM blocks are handled
// before any line-level processing.
func Text(input string) string {
	if input == "" {
		return ""
	}
	out := pemBlockRE.ReplaceAllString(input, Placeholder)
	if strings.Contains(out, "PRIVATE KEY-----") {
		out = pemTruncatedRE.ReplaceAllString(out, Placeholder)
	}
	for _, re := range tokenPatterns {
		out = re.ReplaceAllStringFunc(out, func(match string) string {
			if looksPlaceholder(match) {
				return match
			}
			if strings.HasPrefix(strings.ToLower(match), "bearer ") {
				return "Bearer " + Placeholder
			}
			return Placeholder
		})
	}
	out = assignRE.ReplaceAllStringFunc(out, func(match string) string {
		sub := assignRE.FindStringSubmatch(match)
		if len(sub) != 4 || looksPlaceholder(sub[2]) {
			return match
		}
		return sub[1] + Placeholder + sub[3]
	})
	return out
}

// HasSecret reports whether Text would modify input.
func HasSecret(input string) bool {
	return Text(input) != input
}

func looksPlaceholder(v string) bool {
	low := strings.ToLower(v)
	for _, marker := range []string{"example", "placeholder", "your_", "redacted", "dummy", "changeme", "xxxxxxxx"} {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}
