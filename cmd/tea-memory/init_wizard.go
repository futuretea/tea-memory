package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/futuretea/tea-memory/internal/config"
	"github.com/futuretea/tea-memory/internal/embeddings"
	"github.com/futuretea/tea-memory/internal/localembed"
)

func runInitWizard(out io.Writer, in io.Reader, fileCfg *config.Config, configExisted bool, skipDownload bool) (initOptions, error) {
	sc := bufio.NewScanner(in)
	fmt.Fprintf(out, "tea-memory setup (%s)\n\n", fileCfg.DataDir)

	embSpec, localID, err := promptEmbeddingModel(out, sc, fileCfg, configExisted)
	if err != nil {
		return initOptions{}, err
	}
	opts := initOptions{
		embeddingModel: embSpec,
		localModelID:   localID,
	}
	if localID != "" && !skipDownload {
		if m, ok := localembed.Resolve(localID); ok && !localembed.IsDownloaded(fileCfg.ModelsDir(), m) {
			yes, err := promptYesNo(out, sc, fmt.Sprintf("Download local model %s (%s) now?", m.ID, m.SizeLabel), true)
			if err != nil {
				return initOptions{}, err
			}
			opts.downloadLocal = yes
		}
	}

	llmSpec, setLLM, reuseAuth, setReuseAuth, err := promptLLMSetup(out, sc, fileCfg)
	if err != nil {
		return initOptions{}, err
	}
	opts.llmModel = llmSpec
	opts.setLLM = setLLM
	opts.reuseTeaAuth = reuseAuth
	opts.setReuseAuth = setReuseAuth
	return opts, nil
}

func promptEmbeddingModel(out io.Writer, sc *bufio.Scanner, fileCfg *config.Config, configExisted bool) (string, string, error) {
	choices := []struct {
		id    string
		label string
	}{
		{"multilingual-e5-small", "multilingual-e5-small (~118 MB) — Recommended for Chinese/English + code"},
		{"all-MiniLM-L6-v2", "all-MiniLM-L6-v2 (~23 MB) — Lightweight English-only"},
		{"paraphrase-multilingual-MiniLM-L12-v2", "paraphrase-multilingual-MiniLM-L12-v2 (~118 MB) — Multilingual semantic similarity"},
		{"disabled", "disabled — CJK lexical fallback only (no model download)"},
	}
	defaultSpec := "local:" + recommendedInitModelID
	if configExisted && strings.TrimSpace(fileCfg.Memory.EmbeddingModel) != "" {
		defaultSpec = fileCfg.Memory.EmbeddingModel
	}
	fmt.Fprintln(out, "Step 1/2: Embedding model (local ONNX runs offline; zero silent downloads)")
	for i, c := range choices {
		tags := []string{}
		if c.id != "disabled" {
			if m, ok := localembed.Resolve(c.id); ok && localembed.IsDownloaded(fileCfg.ModelsDir(), m) {
				tags = append(tags, "downloaded")
			}
			if strings.EqualFold(defaultSpec, "local:"+c.id) || strings.EqualFold(defaultSpec, c.id) {
				tags = append(tags, "default")
			}
		} else if strings.EqualFold(defaultSpec, "disabled") || strings.EqualFold(defaultSpec, "none") {
			tags = append(tags, "default")
		}
		suffix := ""
		if len(tags) > 0 {
			suffix = " [" + strings.Join(tags, ", ") + "]"
		}
		fmt.Fprintf(out, "  %d) %s%s\n", i+1, c.label, suffix)
	}
	for range 3 {
		line, err := readPromptLine(out, sc, fmt.Sprintf("Choose [1-4 or provider:model] (Enter keeps %s): ", defaultSpec))
		if err != nil {
			return "", "", err
		}
		if line == "" {
			return normalizeInitEmbeddingModel(defaultSpec)
		}
		switch line {
		case "1", "2", "3", "4":
			return normalizeInitEmbeddingModel(choices[int(line[0]-'1')].id)
		default:
			if spec, lid, err := normalizeInitEmbeddingModel(line); err == nil {
				return spec, lid, nil
			} else {
				fmt.Fprintf(out, "  invalid choice: %v\n", err)
			}
		}
	}
	return "", "", errors.New("too many invalid embedding model inputs")
}

func promptLLMSetup(out io.Writer, sc *bufio.Scanner, fileCfg *config.Config) (llmModel string, setLLM, reuseAuth, setReuse bool, err error) {
	fmt.Fprintln(out, "\nStep 2/2: Optional LLM (auto-extraction, query rewrite, Layer 3 sleep)")
	fmt.Fprintln(out, "  Without an LLM, manual add/search/list and Layer 1-2 sleep still work.")
	current := strings.TrimSpace(fileCfg.Memory.LLMModel)
	prompt := "LLM model (provider:model, e.g. openai:gpt-4o-mini; Enter to skip): "
	if current != "" {
		prompt = fmt.Sprintf("LLM model (provider:model, 'none' to clear; Enter keeps %s): ", current)
	}
	for range 3 {
		line, err := readPromptLine(out, sc, prompt)
		if err != nil {
			return "", false, false, false, err
		}
		if line == "" {
			return current, false, fileCfg.ReuseTeaAuth, false, nil
		}
		spec, err := normalizeInitLLMModel(line)
		if err != nil {
			fmt.Fprintf(out, "  invalid LLM model: %v\n", err)
			continue
		}
		if spec == "" {
			return "", true, fileCfg.ReuseTeaAuth, false, nil
		}
		pid, _, _ := embeddings.ParseModelSpec(spec)
		lowPID := strings.ToLower(pid)
		envHint, hasEnv := canonicalLLMEnvStatus(pid)
		if envHint != "" && !hasEnv && !fileCfg.ReuseTeaAuth {
			_, hasExact := fileCfg.Memory.Providers[pid]
			_, hasLower := fileCfg.Memory.Providers[lowPID]
			if !hasExact && !hasLower {
				yes, err := promptYesNo(out, sc, fmt.Sprintf("No %s detected. Opt in to read-only ~/.tea/auth.json reuse (reuseTeaAuth=true)?", envHint), false)
				if err != nil {
					return "", false, false, false, err
				}
				if yes {
					return spec, true, true, true, nil
				}
			}
		}
		return spec, true, fileCfg.ReuseTeaAuth, false, nil
	}
	return "", false, false, false, errors.New("too many invalid LLM inputs")
}

func readPromptLine(out io.Writer, sc *bufio.Scanner, prompt string) (string, error) {
	fmt.Fprint(out, prompt)
	if !sc.Scan() {
		if err := sc.Err(); err != nil {
			return "", err
		}
		return "", errors.New("init cancelled")
	}
	return strings.TrimSpace(sc.Text()), nil
}

func promptYesNo(out io.Writer, sc *bufio.Scanner, question string, defaultYes bool) (bool, error) {
	hint := "[y/N]"
	if defaultYes {
		hint = "[Y/n]"
	}
	for range 3 {
		line, err := readPromptLine(out, sc, fmt.Sprintf("%s %s: ", question, hint))
		if err != nil {
			return false, err
		}
		if line == "" {
			return defaultYes, nil
		}
		switch strings.ToLower(line) {
		case "y", "yes":
			return true, nil
		case "n", "no":
			return false, nil
		default:
			fmt.Fprintln(out, "  please answer y or n")
		}
	}
	return false, errors.New("too many invalid yes/no inputs")
}
