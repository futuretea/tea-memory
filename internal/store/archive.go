package store

import (
	"context"
	"database/sql"
	"errors"
)

// WordRow is a lightweight id+content row for lexical ranking and vector backfill.
type WordRow struct {
	ID      string
	Content string
}

// ArchiveMemories soft-deletes memories into memory_archive and removes their embeddings.
func (d *DB) ArchiveMemories(ctx context.Context, ids []string, reason, archivedBy, mergedInto string) (int, error) {
	archived := 0
	for _, id := range ids {
		err := d.WriteTx(ctx, func(tx *Tx) error {
			m, err := scanMemory(tx.QueryRowContext(ctx, `
				SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
				FROM memories WHERE id = ?`, id))
			if errors.Is(err, sql.ErrNoRows) {
				return nil
			}
			if err != nil {
				return err
			}
			metaJSON, err := marshalMeta(m.Metadata)
			if err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx, `
				INSERT INTO memory_archive (
					id, original_id, content, metadata, thread_id, message_id, user_id, agent_id, project_id,
					original_created_at, original_updated_at, archived_at, archived_reason, archived_by, merged_into
				) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
				GenerateID(), m.ID, m.Content, metaJSON,
				nullableStr(m.ThreadID), nullableStr(m.MessageID),
				nullableStr(m.UserID), nullableStr(m.AgentID), nullableStr(m.ProjectID),
				m.CreatedAt, m.UpdatedAt, NowISO(), reason, archivedBy, nullableStr(mergedInto),
			); err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id = ?`, id); err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx, `DELETE FROM memories WHERE id = ?`, id); err != nil {
				return err
			}
			archived++
			return nil
		})
		if err != nil {
			return archived, err
		}
	}
	return archived, nil
}

// ListArchive returns archive entries newest first.
func (d *DB) ListArchive(ctx context.Context, runID string, limit, offset int) ([]ArchiveEntry, int, error) {
	if limit <= 0 {
		limit = 50
	}
	if limit > 200 {
		limit = 200
	}
	q := `SELECT id, original_id, content, metadata, thread_id, message_id, user_id, agent_id, project_id,
		original_created_at, original_updated_at, archived_at, archived_reason, archived_by, merged_into
		FROM memory_archive `
	var args []any
	if runID != "" {
		q += `WHERE archived_by = ? `
		args = append(args, runID)
	}
	q += `ORDER BY archived_at DESC LIMIT ? OFFSET ?`
	args = append(args, limit, offset)

	rows, err := d.sql.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()

	items := []ArchiveEntry{}
	for rows.Next() {
		e, err := scanArchiveEntry(rows)
		if err != nil {
			return nil, 0, err
		}
		items = append(items, *e)
	}
	if err := rows.Err(); err != nil {
		return nil, 0, err
	}
	var total int
	countQ := `SELECT COUNT(*) FROM memory_archive`
	var countArgs []any
	if runID != "" {
		countQ += ` WHERE archived_by = ?`
		countArgs = append(countArgs, runID)
	}
	if err := d.sql.QueryRowContext(ctx, countQ, countArgs...).Scan(&total); err != nil {
		return nil, 0, err
	}
	return items, total, nil
}

// GetArchiveEntry fetches one archive row by archive entry id.
func (d *DB) GetArchiveEntry(ctx context.Context, id string) (*ArchiveEntry, error) {
	row := d.sql.QueryRowContext(ctx, `
		SELECT id, original_id, content, metadata, thread_id, message_id, user_id, agent_id, project_id,
			original_created_at, original_updated_at, archived_at, archived_reason, archived_by, merged_into
		FROM memory_archive WHERE id = ?`, id)
	e, err := scanArchiveEntry(row)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	return e, err
}

// RestoreArchive restores an archive entry back into memories with optional recomputed vector.
func (d *DB) RestoreArchive(ctx context.Context, archiveID string, vec []float32) (*Memory, *Memory, error) {
	var restored *Memory
	var mergedTarget *Memory
	err := d.WriteTx(ctx, func(tx *Tx) error {
		e, err := scanArchiveEntry(tx.QueryRowContext(ctx, `
			SELECT id, original_id, content, metadata, thread_id, message_id, user_id, agent_id, project_id,
				original_created_at, original_updated_at, archived_at, archived_reason, archived_by, merged_into
			FROM memory_archive WHERE id = ?`, archiveID))
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		restored, err = InsertMemoryTx(ctx, tx, CreateInput{
			Content:   e.Content,
			Metadata:  e.Metadata,
			ThreadID:  e.ThreadID,
			MessageID: e.MessageID,
			UserID:    e.UserID,
			AgentID:   e.AgentID,
			ProjectID: e.ProjectID,
		}, vec)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, `DELETE FROM memory_archive WHERE id = ?`, archiveID); err != nil {
			return err
		}
		if e.ArchivedReason == "llm_merge" && e.MergedInto != "" {
			t, err := scanMemory(tx.QueryRowContext(ctx, `
				SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
				FROM memories WHERE id = ?`, e.MergedInto))
			if err == nil {
				mergedTarget = t
			}
		}
		return nil
	})
	return restored, mergedTarget, err
}

// WithoutVectors returns up to limit newest memories that lack embeddings.
func (d *DB) WithoutVectors(ctx context.Context, limit int) ([]WordRow, error) {
	if limit <= 0 {
		limit = 200
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, content FROM memories
		WHERE id NOT IN (SELECT memory_id FROM memory_embeddings)
		ORDER BY created_at DESC LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []WordRow
	for rows.Next() {
		var r WordRow
		if err := rows.Scan(&r.ID, &r.Content); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// AddVectorIfUnchanged inserts a vector only if the memory still exists with expectedContent and has no vector yet.
func (d *DB) AddVectorIfUnchanged(ctx context.Context, id, expectedContent string, vec []float32) (bool, error) {
	if len(vec) == 0 {
		return false, nil
	}
	added := false
	err := d.WriteTx(ctx, func(tx *Tx) error {
		var cur string
		err := tx.QueryRowContext(ctx, `SELECT content FROM memories WHERE id = ?`, id).Scan(&cur)
		if errors.Is(err, sql.ErrNoRows) || cur != expectedContent {
			return nil
		}
		if err != nil {
			return err
		}
		var one int
		if err := tx.QueryRowContext(ctx, `SELECT 1 FROM memory_embeddings WHERE memory_id = ?`, id).Scan(&one); err == nil {
			return nil
		} else if !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO memory_embeddings (memory_id, dims, embedding, updated_at) VALUES (?, ?, ?, ?)`,
			id, len(vec), EncodeVector(vec), NowISO(),
		); err != nil {
			return err
		}
		added = true
		return nil
	})
	return added, err
}

// ReplaceAllEmbeddings swaps recomputed embeddings atomically inside one transaction
// while preserving concurrent CRUD mutations: deleted memories are skipped, memories
// whose content changed during rebuild are left untouched, and newly inserted memories
// created after rebuild started retain their own embeddings.
func (d *DB) ReplaceAllEmbeddings(ctx context.Context, vecs map[string][]float32, expectedContent map[string]string, modelName string) error {
	return d.WriteTx(ctx, func(tx *Tx) error {
		now := NowISO()
		// Remove stale vectors belonging to the rebuild snapshot before inserting new ones.
		for id, expected := range expectedContent {
			var cur string
			err := tx.QueryRowContext(ctx, `SELECT content FROM memories WHERE id = ?`, id).Scan(&cur)
			if errors.Is(err, sql.ErrNoRows) {
				_, _ = tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id = ?`, id)
				continue
			}
			if err != nil {
				return err
			}
			if cur != expected {
				// Memory was edited concurrently; leave its up-to-date vector state intact.
				continue
			}
			v := vecs[id]
			if len(v) == 0 {
				if _, err := tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id = ?`, id); err != nil {
					return err
				}
				continue
			}
			if _, err := tx.ExecContext(ctx, `
				INSERT INTO memory_embeddings (memory_id, dims, embedding, updated_at) VALUES (?, ?, ?, ?)
				ON CONFLICT(memory_id) DO UPDATE SET dims=excluded.dims, embedding=excluded.embedding, updated_at=excluded.updated_at`,
				id, len(v), EncodeVector(v), now,
			); err != nil {
				return err
			}
		}
		// Clean up any orphaned embeddings pointing at deleted memories.
		if _, err := tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id NOT IN (SELECT id FROM memories)`); err != nil {
			return err
		}
		if modelName != "" {
			if _, err := tx.ExecContext(ctx, `INSERT OR REPLACE INTO memory_metadata (key, value) VALUES ('embedding_model', ?)`, modelName); err != nil {
				return err
			}
		}
		return nil
	})
}

// GetStats computes aggregate statistics across memories, vectors, and archive via SQL aggregation.
func (d *DB) GetStats(ctx context.Context) (*Stats, error) {
	var total, withVecs, archiveTotal int
	if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM memories`).Scan(&total); err != nil {
		return nil, err
	}
	if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM memory_embeddings WHERE memory_id IN (SELECT id FROM memories)`).Scan(&withVecs); err != nil {
		return nil, err
	}
	if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM memory_archive`).Scan(&archiveTotal); err != nil {
		return nil, err
	}
	st := &Stats{
		Total:          total,
		WithVectors:    withVecs,
		WithoutVectors: max(0, total-withVecs),
		ArchiveTotal:   archiveTotal,
		BySource:       map[string]int{},
		ByAgent:        map[string]int{},
		ByProject:      map[string]int{},
	}
	rows, err := d.sql.QueryContext(ctx, `SELECT metadata, agent_id, project_id FROM memories`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var rawMeta string
		var agentID, projectID sql.NullString
		if err := rows.Scan(&rawMeta, &agentID, &projectID); err != nil {
			return nil, err
		}
		src := unmarshalMeta(rawMeta).Source
		if src == "" {
			src = "unknown"
		}
		st.BySource[src]++
		if agentID.String != "" {
			st.ByAgent[agentID.String]++
		}
		if projectID.String != "" {
			st.ByProject[projectID.String]++
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return st, nil
}

// ListSleepRuns returns sleep run audit rows newest first.
func (d *DB) ListSleepRuns(ctx context.Context, limit int) ([]SleepRun, error) {
	if limit <= 0 {
		limit = 20
	}
	if limit > 100 {
		limit = 100
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, started_at, ended_at, status, trigger, examined, archived_exact, archived_expired,
			archived_orphan, archived_similarity, archived_llm, input_tokens, output_tokens, error
		FROM memory_sleep_runs ORDER BY started_at DESC LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []SleepRun{}
	for rows.Next() {
		var r SleepRun
		var endedAt, errText sql.NullString
		if err := rows.Scan(
			&r.ID, &r.StartedAt, &endedAt, &r.Status, &r.Trigger, &r.Examined,
			&r.ArchivedExact, &r.ArchivedExpired, &r.ArchivedOrphan,
			&r.ArchivedSimilarity, &r.ArchivedLLM, &r.InputTokens, &r.OutputTokens, &errText,
		); err != nil {
			return nil, err
		}
		r.EndedAt = endedAt.String
		r.Error = errText.String
		out = append(out, r)
	}
	return out, rows.Err()
}

func scanArchiveEntry(s rowScanner) (*ArchiveEntry, error) {
	var e ArchiveEntry
	var metaRaw string
	var threadID, messageID, userID, agentID, projectID, mergedInto sql.NullString
	if err := s.Scan(
		&e.ID, &e.OriginalID, &e.Content, &metaRaw,
		&threadID, &messageID, &userID, &agentID, &projectID,
		&e.OriginalCreatedAt, &e.OriginalUpdatedAt,
		&e.ArchivedAt, &e.ArchivedReason, &e.ArchivedBy, &mergedInto,
	); err != nil {
		return nil, err
	}
	e.Metadata = unmarshalMeta(metaRaw)
	e.ThreadID = threadID.String
	e.MessageID = messageID.String
	e.UserID = userID.String
	e.AgentID = agentID.String
	e.ProjectID = projectID.String
	e.MergedInto = mergedInto.String
	return &e, nil
}
