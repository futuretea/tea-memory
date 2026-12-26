package store

import (
	"context"
	"crypto/rand"
	"database/sql"
	"errors"
	"fmt"
	"math/big"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// ErrNotFound reports a missing row.
var ErrNotFound = errors.New("not found")

// Tx wraps an active BEGIN IMMEDIATE SQLite connection transaction.
type Tx struct {
	conn *sql.Conn
}

func (t *Tx) ExecContext(ctx context.Context, query string, args ...any) (sql.Result, error) {
	return t.conn.ExecContext(ctx, query, args...)
}

func (t *Tx) QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error) {
	return t.conn.QueryContext(ctx, query, args...)
}

func (t *Tx) QueryRowContext(ctx context.Context, query string, args ...any) *sql.Row {
	return t.conn.QueryRowContext(ctx, query, args...)
}

// DB wraps the SQLite handle and enforces WAL + BEGIN IMMEDIATE transactions.
type DB struct {
	sql  *sql.DB
	path string
}

// Open initializes the SQLite database in WAL mode and runs idempotent migrations.
func Open(dbPath string) (*DB, error) {
	if dbPath != ":memory:" {
		if err := os.MkdirAll(filepath.Dir(dbPath), 0o700); err != nil {
			return nil, fmt.Errorf("create db dir: %w", err)
		}
	}
	dsn := dbPath
	if dbPath != ":memory:" {
		u := url.URL{
			Scheme:   "file",
			Path:     filepath.ToSlash(dbPath),
			RawQuery: "_pragma=journal_mode(WAL)&_pragma=busy_timeout(5000)&_pragma=foreign_keys(ON)&_pragma=synchronous(NORMAL)",
		}
		dsn = u.String()
	}
	handle, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	if dbPath == ":memory:" {
		handle.SetMaxOpenConns(1)
	} else {
		handle.SetMaxOpenConns(4)
	}
	if err := handle.Ping(); err != nil {
		_ = handle.Close()
		return nil, fmt.Errorf("ping sqlite: %w", err)
	}
	d := &DB{sql: handle, path: dbPath}
	if err := d.migrate(); err != nil {
		_ = handle.Close()
		return nil, err
	}
	if dbPath != ":memory:" {
		for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
			_ = os.Chmod(p, 0o600)
		}
	}
	return d, nil
}

// Close releases the underlying SQLite handle.
func (d *DB) Close() error {
	if d == nil || d.sql == nil {
		return nil
	}
	return d.sql.Close()
}

// SQL exposes the underlying *sql.DB for internal read queries.
func (d *DB) SQL() *sql.DB { return d.sql }

// WriteTx executes fn inside an explicit BEGIN IMMEDIATE transaction.
func (d *DB) WriteTx(ctx context.Context, fn func(tx *Tx) error) error {
	conn, err := d.sql.Conn(ctx)
	if err != nil {
		return err
	}
	defer conn.Close()

	if _, err := conn.ExecContext(ctx, `BEGIN IMMEDIATE`); err != nil {
		return err
	}
	committed := false
	defer func() {
		if !committed {
			_, _ = conn.ExecContext(context.Background(), `ROLLBACK`)
		}
	}()

	if err := fn(&Tx{conn: conn}); err != nil {
		return err
	}
	if _, err := conn.ExecContext(ctx, `COMMIT`); err != nil {
		return err
	}
	committed = true
	return nil
}

func (d *DB) migrate() error {
	stmts := []string{
		`CREATE TABLE IF NOT EXISTS memories (
			id TEXT PRIMARY KEY,
			content TEXT NOT NULL,
			metadata TEXT NOT NULL,
			thread_id TEXT,
			message_id TEXT,
			user_id TEXT,
			agent_id TEXT,
			project_id TEXT,
			created_at TEXT NOT NULL,
			updated_at TEXT NOT NULL
		)`,
		`CREATE TABLE IF NOT EXISTS memory_embeddings (
			memory_id TEXT PRIMARY KEY,
			dims INTEGER NOT NULL,
			embedding BLOB NOT NULL,
			updated_at TEXT NOT NULL
		)`,
		`CREATE TABLE IF NOT EXISTS memory_metadata (
			key TEXT PRIMARY KEY,
			value TEXT NOT NULL
		)`,
		`CREATE TABLE IF NOT EXISTS memory_archive (
			id TEXT PRIMARY KEY,
			original_id TEXT NOT NULL,
			content TEXT NOT NULL,
			metadata TEXT NOT NULL,
			thread_id TEXT,
			message_id TEXT,
			user_id TEXT,
			agent_id TEXT,
			project_id TEXT,
			original_created_at TEXT NOT NULL,
			original_updated_at TEXT NOT NULL,
			archived_at TEXT NOT NULL,
			archived_reason TEXT NOT NULL,
			archived_by TEXT NOT NULL,
			merged_into TEXT
		)`,
		`CREATE TABLE IF NOT EXISTS memory_sleep_runs (
			id TEXT PRIMARY KEY,
			started_at TEXT NOT NULL,
			ended_at TEXT,
			status TEXT NOT NULL,
			trigger TEXT NOT NULL,
			examined INTEGER NOT NULL DEFAULT 0,
			archived_exact INTEGER NOT NULL DEFAULT 0,
			archived_expired INTEGER NOT NULL DEFAULT 0,
			archived_orphan INTEGER NOT NULL DEFAULT 0,
			archived_similarity INTEGER NOT NULL DEFAULT 0,
			archived_llm INTEGER NOT NULL DEFAULT 0,
			input_tokens INTEGER NOT NULL DEFAULT 0,
			output_tokens INTEGER NOT NULL DEFAULT 0,
			error TEXT
		)`,
		`CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC)`,
		`CREATE INDEX IF NOT EXISTS idx_memories_updated_at ON memories(updated_at DESC)`,
		`CREATE INDEX IF NOT EXISTS idx_memories_thread_id ON memories(thread_id)`,
		`CREATE INDEX IF NOT EXISTS idx_memories_user_id ON memories(user_id)`,
		`CREATE INDEX IF NOT EXISTS idx_memories_agent_id ON memories(agent_id)`,
		`CREATE INDEX IF NOT EXISTS idx_memories_project_id ON memories(project_id)`,
		`CREATE INDEX IF NOT EXISTS idx_memory_archive_archived_at ON memory_archive(archived_at DESC)`,
		`CREATE INDEX IF NOT EXISTS idx_memory_archive_archived_by ON memory_archive(archived_by)`,
		`CREATE INDEX IF NOT EXISTS idx_memory_archive_user_id ON memory_archive(user_id)`,
		`CREATE INDEX IF NOT EXISTS idx_memory_sleep_runs_started_at ON memory_sleep_runs(started_at DESC)`,
	}
	for _, stmt := range append(stmts, embeddingRevisionTriggers()...) {
		if _, err := d.sql.Exec(stmt); err != nil {
			return fmt.Errorf("migrate sqlite: %w", err)
		}
	}
	return nil
}

// Track vector writes from every connection, including older clients. The
// revision commits or rolls back with the rows; access updates never touch it.
func embeddingRevisionTriggers() []string {
	var triggers []string
	for _, op := range []string{"INSERT", "UPDATE", "DELETE"} {
		triggers = append(triggers, fmt.Sprintf(`CREATE TRIGGER IF NOT EXISTS embedding_revision_%[1]s
			AFTER %[1]s ON memory_embeddings BEGIN
				INSERT INTO memory_metadata(key, value) VALUES ('embedding_revision', 1)
				ON CONFLICT(key) DO UPDATE SET value = value + 1;
			END`, op))
	}
	return triggers
}

// GenerateID generates a time-prefixed random base-36 identifier.
func GenerateID() string {
	const digits = "0123456789abcdefghijklmnopqrstuvwxyz"
	var b strings.Builder
	b.WriteString(strconv.FormatInt(time.Now().UnixMilli(), 36))
	max := big.NewInt(36)
	for range 11 {
		n, err := rand.Int(rand.Reader, max)
		if err != nil {
			b.WriteByte('0')
			continue
		}
		b.WriteByte(digits[n.Int64()])
	}
	return b.String()
}

// NowISO returns the current UTC timestamp in RFC3339 millisecond format.
func NowISO() string {
	return time.Now().UTC().Format("2006-01-02T15:04:05.000Z")
}

func nullableStr(s string) any {
	if s == "" {
		return nil
	}
	return s
}
