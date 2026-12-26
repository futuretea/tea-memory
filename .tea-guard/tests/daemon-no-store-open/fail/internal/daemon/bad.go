package daemon

import "github.com/futuretea/tea-memory/internal/store"

func badOpen(path string) (*store.DB, error) {
	return store.Open(path)
}
