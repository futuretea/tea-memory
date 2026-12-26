//go:build unix

package daemon

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
)

// Lock holds a kernel-enforced advisory flock for the daemon lifetime.
// Because the lock is tied to the open file descriptor, crashes release it
// atomically with zero TOCTOU race and Release never unlinks another owner's lock.
type Lock struct {
	file *os.File
}

// AcquireLock acquires a non-blocking exclusive flock on lockPath.
func AcquireLock(lockPath string) (*Lock, error) {
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return nil, fmt.Errorf("daemon already running (lock held: %s)", lockPath)
		}
		return nil, fmt.Errorf("acquire daemon flock: %w", err)
	}
	payload, _ := json.Marshal(map[string]any{
		"pid":       os.Getpid(),
		"startedAt": time.Now().UTC().Format(time.RFC3339),
	})
	_ = f.Truncate(0)
	_, _ = f.Seek(0, 0)
	_, _ = f.Write(append(payload, '\n'))
	_ = f.Sync()
	return &Lock{file: f}, nil
}

// Release unlocks and closes the lock descriptor without unlinking the shared inode.
func (l *Lock) Release() {
	if l == nil || l.file == nil {
		return
	}
	_ = syscall.Flock(int(l.file.Fd()), syscall.LOCK_UN)
	_ = l.file.Close()
	l.file = nil
}

// IsLockHeld reports whether another process currently holds the exclusive flock on
// lockPath without creating lockPath or its parent directory when absent.
func IsLockHeld(lockPath string) (bool, error) {
	f, err := os.OpenFile(lockPath, os.O_RDWR, 0)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return true, nil
		}
		return false, err
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	return false, nil
}

func detachProc(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}
