package store

import (
	"context"
	"database/sql"
	"errors"
)

// EmbeddingRow pairs a memory ID with its decoded float32 embedding vector.
type EmbeddingRow struct {
	MemoryID string
	Vec      []float32
}

// CreateSleepRun inserts a new running sleep audit row.
func (d *DB) CreateSleepRun(ctx context.Context, id, trigger, startedAt string) error {
	return d.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx, `
			INSERT INTO memory_sleep_runs (
				id, started_at, ended_at, status, trigger, examined,
				archived_exact, archived_expired, archived_orphan, archived_similarity, archived_llm,
				input_tokens, output_tokens, error
			) VALUES (?, ?, NULL, 'running', ?, 0, 0, 0, 0, 0, 0, 0, 0, NULL)`,
			id, startedAt, trigger,
		)
		return err
	})
}

// FinishSleepRun updates a sleep run row with final status, counts, token usage, and optional error.
func (d *DB) FinishSleepRun(ctx context.Context, run SleepRun) error {
	return d.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx, `
			UPDATE memory_sleep_runs
			SET ended_at = ?, status = ?, examined = ?,
				archived_exact = ?, archived_expired = ?, archived_orphan = ?,
				archived_similarity = ?, archived_llm = ?,
				input_tokens = ?, output_tokens = ?, error = ?
			WHERE id = ?`,
			run.EndedAt, run.Status, run.Examined,
			run.ArchivedExact, run.ArchivedExpired, run.ArchivedOrphan,
			run.ArchivedSimilarity, run.ArchivedLLM,
			run.InputTokens, run.OutputTokens, nullableStr(run.Error),
			run.ID,
		)
		return err
	})
}

// GetSleepRun fetches one sleep run row by id.
func (d *DB) GetSleepRun(ctx context.Context, id string) (*SleepRun, error) {
	var r SleepRun
	var endedAt, errText sql.NullString
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, started_at, ended_at, status, trigger, examined, archived_exact, archived_expired,
			archived_orphan, archived_similarity, archived_llm, input_tokens, output_tokens, error
		FROM memory_sleep_runs WHERE id = ?`, id).Scan(
		&r.ID, &r.StartedAt, &endedAt, &r.Status, &r.Trigger, &r.Examined,
		&r.ArchivedExact, &r.ArchivedExpired, &r.ArchivedOrphan,
		&r.ArchivedSimilarity, &r.ArchivedLLM, &r.InputTokens, &r.OutputTokens, &errText,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	r.EndedAt = endedAt.String
	r.Error = errText.String
	return &r, nil
}

// HealInterruptedSleepRuns marks any stale 'running' rows from previous crashes as failed.
func (d *DB) HealInterruptedSleepRuns(ctx context.Context) (int64, error) {
	var healed int64
	err := d.WriteTx(ctx, func(tx *Tx) error {
		res, err := tx.ExecContext(ctx, `
			UPDATE memory_sleep_runs
			SET status = 'failed', ended_at = ?, error = 'interrupted'
			WHERE status = 'running'`, NowISO())
		if err != nil {
			return err
		}
		healed, err = res.RowsAffected()
		return err
	})
	return healed, err
}

// PurgeArchiveBefore permanently removes archive rows older than cutoffISO.
func (d *DB) PurgeArchiveBefore(ctx context.Context, cutoffISO string) (int64, error) {
	var purged int64
	err := d.WriteTx(ctx, func(tx *Tx) error {
		res, err := tx.ExecContext(ctx, `DELETE FROM memory_archive WHERE archived_at < ?`, cutoffISO)
		if err != nil {
			return err
		}
		purged, err = res.RowsAffected()
		return err
	})
	return purged, err
}

// CountArchive returns the total number of rows in memory_archive.
func (d *DB) CountArchive(ctx context.Context) (int, error) {
	var n int
	err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM memory_archive`).Scan(&n)
	return n, err
}

// ListAllMemories returns every stored memory ordered newest updated first.
func (d *DB) ListAllMemories(ctx context.Context) ([]Memory, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
		FROM memories ORDER BY updated_at DESC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Memory
	for rows.Next() {
		m, err := scanMemory(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, *m)
	}
	return out, rows.Err()
}

// ListMemoriesForNamespace returns all memories belonging to one user namespace ("" means NULL/empty).
func (d *DB) ListMemoriesForNamespace(ctx context.Context, userID string) ([]Memory, error) {
	var rows *sql.Rows
	var err error
	if userID == "" {
		rows, err = d.sql.QueryContext(ctx, `
			SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
			FROM memories WHERE user_id IS NULL OR user_id = '' ORDER BY updated_at DESC`)
	} else {
		rows, err = d.sql.QueryContext(ctx, `
			SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
			FROM memories WHERE user_id = ? ORDER BY updated_at DESC`, userID)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Memory
	for rows.Next() {
		m, err := scanMemory(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, *m)
	}
	return out, rows.Err()
}

// ListDistinctUserIDs returns distinct user_id namespaces ("" represents NULL/empty).
func (d *DB) ListDistinctUserIDs(ctx context.Context) ([]string, error) {
	rows, err := d.sql.QueryContext(ctx, `SELECT DISTINCT COALESCE(user_id, '') FROM memories ORDER BY 1`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var u string
		if err := rows.Scan(&u); err != nil {
			return nil, err
		}
		out = append(out, u)
	}
	return out, rows.Err()
}

// ListEmbeddingsForNamespace loads decoded embeddings for one user namespace ("" means global/NULL user_id).
func (d *DB) ListEmbeddingsForNamespace(ctx context.Context, userID string) ([]EmbeddingRow, error) {
	var rows *sql.Rows
	var err error
	if userID == "" {
		rows, err = d.sql.QueryContext(ctx, `
			SELECT e.memory_id, e.embedding
			FROM memory_embeddings e
			INNER JOIN memories m ON m.id = e.memory_id
			WHERE m.user_id IS NULL OR m.user_id = ''
			ORDER BY e.rowid`)
	} else {
		rows, err = d.sql.QueryContext(ctx, `
			SELECT e.memory_id, e.embedding
			FROM memory_embeddings e
			INNER JOIN memories m ON m.id = e.memory_id
			WHERE m.user_id = ?
			ORDER BY e.rowid`, userID)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []EmbeddingRow
	for rows.Next() {
		var id string
		var blob []byte
		if err := rows.Scan(&id, &blob); err != nil {
			return nil, err
		}
		if vec, ok := DecodeVector(blob); ok {
			out = append(out, EmbeddingRow{MemoryID: id, Vec: vec})
		}
	}
	return out, rows.Err()
}
