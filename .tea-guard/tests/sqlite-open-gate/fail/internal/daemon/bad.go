package daemon

import "database/sql"

func openBad(path string) (*sql.DB, error) {
	return sql.Open("sqlite", path)
}
