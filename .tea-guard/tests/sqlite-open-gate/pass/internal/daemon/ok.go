package daemon

import "github.com/futuretea/tea-memory/internal/store"

func openOK(path string) (*store.DB, error) {
	return store.Open(path)
}
