package daemon

import (
	"errors"

	"github.com/futuretea/tea-memory/internal/store"
)

func isMissing(err error) bool {
	return errors.Is(err, store.ErrNotFound)
}
