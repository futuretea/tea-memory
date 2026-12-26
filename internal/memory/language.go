package memory

import (
	"context"
	"strings"
	"unicode"

	"github.com/futuretea/tea-memory/internal/store"
)

// DetectLanguage identifies when user prose is predominantly Chinese, Japanese, or Korean
// so LLM extraction/synthesis locks onto that language instead of drifting to English.
// Fenced code blocks and path/URL/code-like tokens do not contribute Latin letters.
func DetectLanguage(text string) string {
	var han, kana, hangul, latin int
	for i, part := range strings.Split(text, "```") {
		code := i%2 == 1
		for _, tok := range strings.Fields(part) {
			codeish := code || strings.ContainsAny(tok, "/\\._`~=$@{}<>[]|#")
			for _, r := range tok {
				switch {
				case unicode.Is(unicode.Hiragana, r), unicode.Is(unicode.Katakana, r):
					kana++
				case unicode.Is(unicode.Hangul, r):
					hangul++
				case unicode.Is(unicode.Han, r):
					han++
				case !codeish && r < 0x80 && unicode.IsLetter(r):
					latin++
				}
			}
		}
	}
	cjk := han + kana + hangul
	if cjk < 4 || cjk*4 < latin {
		return ""
	}
	switch {
	case kana >= 2:
		return "Japanese"
	case hangul > han:
		return "Korean"
	default:
		return "Chinese"
	}
}

// DominantLanguage returns the majority CJK language among contents, or "" when
// English / other languages are at least as common.
func DominantLanguage(contents []string) string {
	votes := map[string]int{}
	for _, c := range contents {
		votes[DetectLanguage(c)]++
	}
	best := ""
	for _, lang := range []string{"Chinese", "Japanese", "Korean"} {
		if votes[lang] > votes[best] {
			best = lang
		}
	}
	return best
}

// StoredMemoriesLanguage inspects the newest 40 memories to determine the store's
// dominant CJK language when the current turn alone is inconclusive.
func (s *Service) StoredMemoriesLanguage(ctx context.Context) string {
	mems, err := s.DB.ListMemories(ctx, store.ListFilter{Limit: 40})
	if err != nil || len(mems) == 0 {
		return ""
	}
	contents := make([]string, len(mems))
	for i, m := range mems {
		contents[i] = m.Content
	}
	return DominantLanguage(contents)
}

// LanguageHintLine builds the explicit language-lock instruction for extraction prompts.
func LanguageHintLine(lang string) string {
	if lang == "" {
		return ""
	}
	return "\n\nLANGUAGE: The user writes in " + lang + ". Write every memory's \"content\" in " + lang + ", not English, keeping names, code, file paths and product names as they are."
}
