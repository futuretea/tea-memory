//go:build !unix

package daemon

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

// Lock holds a single-instance daemon lock file on non-Unix platforms.
type Lock struct {
	path string
	file *os.File
}

// AcquireLock creates an exclusive daemon lock file.
func AcquireLock(lockPath string) (*Lock, error) {
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			return nil, fmt.Errorf("daemon already running (lock exists: %s)", lockPath)
		}
		return nil, err
	}
	payload, _ := json.Marshal(map[string]any{
		"pid":       os.Getpid(),
		"startedAt": time.Now().UTC().Format(time.RFC3339),
	})
	_, _ = f.Write(append(payload, '\n'))
	return &Lock{path: lockPath, file: f}, nil
}

// Release closes and removes the owned lock file.
func (l *Lock) Release() {
	if l == nil {
		return
	}
	if l.file != nil {
		_ = l.file.Close()
		l.file = nil
	}
	if l.path != "" {
		_ = os.Remove(l.path)
		l.path = ""
	}
}

// IsLockHeld reports whether lockPath currently exists on non-Unix platforms
// without creating lockPath or its parent directory.
func IsLockHeld(lockPath string) (bool, error) {
	_, err := os.Stat(lockPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

func detachProc(_ *exec.Cmd) {}
