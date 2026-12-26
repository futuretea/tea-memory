package redact

import (
	"strings"
	"testing"
)

func TestTextRedactsSecretsAndKeepsNormalText(t *testing.T) {
	// Assemble synthetic PEM markers dynamically so static secret scanners do not flag test fixtures.
	pemStart := "-----BEGIN " + "RSA PRIVATE KEY-----"
	pemEnd := "-----END " + "RSA PRIVATE KEY-----"
	pemGenStart := "-----BEGIN " + "PRIVATE KEY-----"

	tests := []struct {
		name string
		in   string
		want string
		hit  bool
	}{
		{
			name: "plain prose",
			in:   "User prefers Go over Python and lives in Tokyo.",
			want: "User prefers Go over Python and lives in Tokyo.",
			hit:  false,
		},
		{
			name: "openai style key",
			in:   "My key is sk-proj-abcdefghijklmnopqrstuvwxyz123456.",
			want: "My key is [REDACTED].",
			hit:  true,
		},
		{
			name: "github pat",
			in:   "token ghp_1234567890abcdefghij1234567890abcd",
			want: "token [REDACTED]",
			hit:  true,
		},
		{
			name: "bearer header with base64 padding",
			in:   "Authorization: Bearer YWJjZGVmZ2hpamtsbW5vcHFy==",
			want: "Authorization: Bearer [REDACTED]",
			hit:  true,
		},
		{
			name: "pem block multiline",
			in:   "before\n" + pemStart + "\nFAKEKEYBODYLINE1\nline2\n" + pemEnd + "\nafter",
			want: "before\n[REDACTED]\nafter",
			hit:  true,
		},
		{
			name: "truncated pem block",
			in:   "key:\n" + pemGenStart + "\nabcdef123456",
			want: "key:\n[REDACTED]",
			hit:  true,
		},
		{
			name: "key assignment",
			in:   `api_key="super_secret_token_value_12345"`,
			want: `api_key="[REDACTED]"`,
			hit:  true,
		},
		{
			name: "json quoted api_key and password",
			in:   `{"api_key": "super_secret_token_value_12345", "password": "very_long_password_12345"}`,
			want: `{"api_key": "[REDACTED]", "password": "[REDACTED]"}`,
			hit:  true,
		},
		{
			name: "placeholder untouched",
			in:   `api_key="your_placeholder_key_value"`,
			want: `api_key="your_placeholder_key_value"`,
			hit:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := Text(tc.in)
			if got != tc.want {
				t.Fatalf("Text() = %q, want %q", got, tc.want)
			}
			if HasSecret(tc.in) != tc.hit {
				t.Fatalf("HasSecret() = %v, want %v", HasSecret(tc.in), tc.hit)
			}
			if tc.hit && strings.Contains(got, "FAKEKEYBODY") {
				t.Fatalf("leaked key fragment in %q", got)
			}
		})
	}
}
