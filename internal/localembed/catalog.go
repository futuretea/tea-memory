package localembed

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ModelInfo describes one curated local quantized ONNX embedding model.
type ModelInfo struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	HuggingfaceID string `json:"huggingfaceId"`
	Dimensions    int    `json:"dimensions"`
	SizeLabel     string `json:"sizeLabel"`
	Description   string `json:"description"`
	Downloaded    bool   `json:"downloaded"`
}

// Catalog lists the curated local models supported natively by embedrun.
var Catalog = []ModelInfo{
	{
		ID:            "all-MiniLM-L6-v2",
		Name:          "MiniLM L6 v2",
		HuggingfaceID: "Xenova/all-MiniLM-L6-v2",
		Dimensions:    384,
		SizeLabel:     "~23 MB",
		Description:   "Fast and lightweight English-first embeddings.",
	},
	{
		ID:            "multilingual-e5-small",
		Name:          "Multilingual E5 Small",
		HuggingfaceID: "Xenova/multilingual-e5-small",
		Dimensions:    384,
		SizeLabel:     "~118 MB",
		Description:   "Multilingual support (100+ languages including CJK).",
	},
	{
		ID:            "paraphrase-multilingual-MiniLM-L12-v2",
		Name:          "Paraphrase Multilingual MiniLM",
		HuggingfaceID: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
		Dimensions:    384,
		SizeLabel:     "~118 MB",
		Description:   "Multilingual semantic similarity embeddings.",
	},
}

// DefaultModelID is the lightweight default local embedding model.
const DefaultModelID = "all-MiniLM-L6-v2"

// Resolve looks up a model by short ID or HuggingFace ID. Empty id picks the default.
func Resolve(id string) (ModelInfo, bool) {
	id = strings.TrimSpace(id)
	if id == "" {
		return Catalog[0], true
	}
	for _, m := range Catalog {
		if m.ID == id || m.HuggingfaceID == id {
			return m, true
		}
	}
	return ModelInfo{}, false
}

// modelFiles lists required artifacts downloaded smallest-first so presence of
// the ONNX model indicates a complete download.
var modelFiles = []string{
	"config.json",
	"tokenizer_config.json",
	"tokenizer.json",
	"onnx/model_quantized.onnx",
}

// ModelDir returns the safe on-disk directory for a catalog model under cacheDir,
// refusing path traversal and any symlink along cacheDir or descendant components.
func ModelDir(cacheDir string, m ModelInfo) (string, error) {
	if strings.Contains(m.HuggingfaceID, "..") || strings.HasPrefix(m.HuggingfaceID, "/") {
		return "", errors.New("localembed: invalid model path")
	}
	base, err := filepath.Abs(cacheDir)
	if err != nil {
		return "", err
	}
	dir := filepath.Join(base, filepath.FromSlash(m.HuggingfaceID))
	rel, err := filepath.Rel(base, dir)
	if err != nil || strings.HasPrefix(rel, "..") {
		return "", errors.New("localembed: path escapes cache dir")
	}
	if err := refuseSymlinks(base, dir); err != nil {
		return "", err
	}
	return dir, nil
}

// refuseSymlinks checks cacheDir itself and every existing path component from
// cacheDir down to target, failing closed if any component is a symbolic link.
func refuseSymlinks(base, target string) error {
	if st, err := os.Lstat(base); err == nil {
		if st.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("localembed: refusing symlink at %s", base)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	rel, err := filepath.Rel(base, target)
	if err != nil || strings.HasPrefix(rel, "..") {
		return errors.New("localembed: path escapes cache dir")
	}
	if rel == "." {
		return nil
	}
	cur := base
	for _, part := range strings.Split(rel, string(filepath.Separator)) {
		if part == "" || part == "." {
			continue
		}
		cur = filepath.Join(cur, part)
		st, err := os.Lstat(cur)
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		if st.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("localembed: refusing symlink at %s", cur)
		}
	}
	return nil
}

// IsDownloaded reports whether all required model artifacts exist as regular files
// with no symbolic links in their path.
func IsDownloaded(cacheDir string, m ModelInfo) bool {
	dir, err := ModelDir(cacheDir, m)
	if err != nil {
		return false
	}
	base, err := filepath.Abs(cacheDir)
	if err != nil {
		return false
	}
	for _, rel := range modelFiles {
		p := filepath.Join(dir, filepath.FromSlash(rel))
		if err := refuseSymlinks(base, p); err != nil {
			return false
		}
		st, err := os.Lstat(p)
		if err != nil || !st.Mode().IsRegular() {
			return false
		}
	}
	return true
}
