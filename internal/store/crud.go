package store

import (
	"context"
	"database/sql"
	"errors"
	"strings"

	"github.com/futuretea/tea-memory/internal/redact"
)

// CreateInput defines fields for inserting a memory.
type CreateInput struct {
	Content   string
	Metadata  MemoryMetadata
	ThreadID  string
	MessageID string
	UserID    string
	AgentID   string
	ProjectID string
}

// UpdateInput defines fields for updating an existing memory.
type UpdateInput struct {
	Content  *string
	Metadata *MemoryMetadata
}

// InsertMemoryTx inserts a memory and optional embedding inside an active Tx.
// Content is always redacted before persistence.
func InsertMemoryTx(ctx context.Context, tx *Tx, in CreateInput, vec []float32) (*Memory, error) {
	clean := strings.TrimSpace(redact.Text(in.Content))
	if clean == "" {
		return nil, errors.New("content is required")
	}
	id := GenerateID()
	now := NowISO()
	meta := DefaultMetadata(in.Metadata)
	metaJSON, err := marshalMeta(meta)
	if err != nil {
		return nil, err
	}
	_, err = tx.ExecContext(ctx, `
		INSERT INTO memories (id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		id, clean, metaJSON,
		nullableStr(in.ThreadID), nullableStr(in.MessageID),
		nullableStr(in.UserID), nullableStr(in.AgentID), nullableStr(in.ProjectID),
		now, now,
	)
	if err != nil {
		return nil, err
	}
	if len(vec) > 0 {
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO memory_embeddings (memory_id, dims, embedding, updated_at)
			VALUES (?, ?, ?, ?)`,
			id, len(vec), EncodeVector(vec), now,
		); err != nil {
			return nil, err
		}
	}
	return &Memory{
		ID:        id,
		Content:   clean,
		Metadata:  meta,
		ThreadID:  in.ThreadID,
		MessageID: in.MessageID,
		UserID:    in.UserID,
		AgentID:   in.AgentID,
		ProjectID: in.ProjectID,
		CreatedAt: now,
		UpdatedAt: now,
	}, nil
}

// CreateMemory inserts a memory (and optional vector) in one transaction.
func (d *DB) CreateMemory(ctx context.Context, in CreateInput, vec []float32) (*Memory, error) {
	var created *Memory
	err := d.WriteTx(ctx, func(tx *Tx) error {
		var err error
		created, err = InsertMemoryTx(ctx, tx, in, vec)
		return err
	})
	return created, err
}

// GetMemory fetches a single memory by id.
func (d *DB) GetMemory(ctx context.Context, id string) (*Memory, error) {
	row := d.sql.QueryRowContext(ctx, `
		SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
		FROM memories WHERE id = ?`, id)
	m, err := scanMemory(row)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	return m, err
}

// GetMemoriesByIDs fetches memories matching ids.
func (d *DB) GetMemoriesByIDs(ctx context.Context, ids []string) ([]Memory, error) {
	if len(ids) == 0 {
		return []Memory{}, nil
	}
	marks := make([]string, len(ids))
	args := make([]any, len(ids))
	for i, id := range ids {
		marks[i] = "?"
		args[i] = id
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
		FROM memories WHERE id IN (`+strings.Join(marks, ",")+`)`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	return scanMemories(rows)
}

func filterWhere(f ListFilter) (string, []any) {
	var conds []string
	var args []any
	if f.ThreadID != "" {
		conds = append(conds, "thread_id = ?")
		args = append(args, f.ThreadID)
	}
	if f.UserID != "" {
		conds = append(conds, "user_id = ?")
		args = append(args, f.UserID)
	}
	if f.AgentID != "" {
		conds = append(conds, "agent_id = ?")
		args = append(args, f.AgentID)
	}
	if f.ProjectID != "" {
		conds = append(conds, "project_id = ?")
		args = append(args, f.ProjectID)
	}
	if len(conds) == 0 {
		return "", nil
	}
	return "WHERE " + strings.Join(conds, " AND "), args
}

// ListMemories lists newest memories first with optional filtering and pagination.
func (d *DB) ListMemories(ctx context.Context, f ListFilter) ([]Memory, error) {
	where, args := filterWhere(f)
	limit := f.Limit
	if limit <= 0 {
		limit = 100
	}
	q := `SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
		FROM memories ` + where + ` ORDER BY created_at DESC, id DESC LIMIT ?`
	args = append(args, limit)
	if f.Offset > 0 {
		q += ` OFFSET ?`
		args = append(args, f.Offset)
	}
	rows, err := d.sql.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	return scanMemories(rows)
}

// CountMemories returns total memories matching f.
func (d *DB) CountMemories(ctx context.Context, f ListFilter) (int, error) {
	where, args := filterWhere(f)
	var n int
	err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM memories `+where, args...).Scan(&n)
	return n, err
}

// UpdateMemory updates content/metadata and either replaces or drops the embedding.
func (d *DB) UpdateMemory(ctx context.Context, id string, in UpdateInput, vec []float32, dropVec bool) (*Memory, error) {
	var updated *Memory
	err := d.WriteTx(ctx, func(tx *Tx) error {
		cur, err := scanMemory(tx.QueryRowContext(ctx, `
			SELECT id, content, metadata, thread_id, message_id, user_id, agent_id, project_id, created_at, updated_at
			FROM memories WHERE id = ?`, id))
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		newContent := cur.Content
		if in.Content != nil {
			c := strings.TrimSpace(redact.Text(*in.Content))
			if c != "" {
				newContent = c
			}
		}
		meta := cur.Metadata
		if in.Metadata != nil {
			meta = mergeMetadata(meta, *in.Metadata)
		}
		metaJSON, err := marshalMeta(meta)
		if err != nil {
			return err
		}
		now := NowISO()
		if _, err := tx.ExecContext(ctx, `
			UPDATE memories SET content = ?, metadata = ?, updated_at = ? WHERE id = ?`,
			newContent, metaJSON, now, id,
		); err != nil {
			return err
		}
		switch {
		case len(vec) > 0:
			_, err = tx.ExecContext(ctx, `
				INSERT INTO memory_embeddings (memory_id, dims, embedding, updated_at)
				VALUES (?, ?, ?, ?)
				ON CONFLICT(memory_id) DO UPDATE SET dims=excluded.dims, embedding=excluded.embedding, updated_at=excluded.updated_at`,
				id, len(vec), EncodeVector(vec), now,
			)
		case dropVec:
			_, err = tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id = ?`, id)
		}
		if err != nil {
			return err
		}
		cur.Content = newContent
		cur.Metadata = meta
		cur.UpdatedAt = now
		updated = cur
		return nil
	})
	return updated, err
}

// DeleteMemory deletes a single memory and its embedding.
func (d *DB) DeleteMemory(ctx context.Context, id string) error {
	return d.WriteTx(ctx, func(tx *Tx) error {
		if _, err := tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id = ?`, id); err != nil {
			return err
		}
		res, err := tx.ExecContext(ctx, `DELETE FROM memories WHERE id = ?`, id)
		if err != nil {
			return err
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		if n == 0 {
			return ErrNotFound
		}
		return nil
	})
}

// ClearMemories deletes all memories (or those matching f) and their embeddings.
func (d *DB) ClearMemories(ctx context.Context, f ListFilter) (int64, error) {
	where, args := filterWhere(f)
	var deleted int64
	err := d.WriteTx(ctx, func(tx *Tx) error {
		if where == "" {
			if _, err := tx.ExecContext(ctx, `DELETE FROM memory_embeddings`); err != nil {
				return err
			}
			res, err := tx.ExecContext(ctx, `DELETE FROM memories`)
			if err != nil {
				return err
			}
			deleted, err = res.RowsAffected()
			return err
		}
		if _, err := tx.ExecContext(ctx, `DELETE FROM memory_embeddings WHERE memory_id IN (SELECT id FROM memories `+where+`)`, args...); err != nil {
			return err
		}
		res, err := tx.ExecContext(ctx, `DELETE FROM memories `+where, args...)
		if err != nil {
			return err
		}
		deleted, err = res.RowsAffected()
		return err
	})
	return deleted, err
}

// BumpAccessCounts increments accessCount and lastAccessedAt for retrieved memories.
func (d *DB) BumpAccessCounts(ctx context.Context, ids []string) error {
	if len(ids) == 0 {
		return nil
	}
	return d.WriteTx(ctx, func(tx *Tx) error {
		now := NowISO()
		for _, id := range ids {
			var rawMeta string
			err := tx.QueryRowContext(ctx, `SELECT metadata FROM memories WHERE id = ?`, id).Scan(&rawMeta)
			if errors.Is(err, sql.ErrNoRows) {
				continue
			}
			if err != nil {
				return err
			}
			meta := unmarshalMeta(rawMeta)
			meta.AccessCount++
			meta.LastAccessedAt = now
			encoded, err := marshalMeta(meta)
			if err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx, `UPDATE memories SET metadata = ?, updated_at = ? WHERE id = ?`, encoded, now, id); err != nil {
				return err
			}
		}
		return nil
	})
}

// GetMeta reads a key from memory_metadata.
func (d *DB) GetMeta(ctx context.Context, key string) (string, bool, error) {
	var v string
	err := d.sql.QueryRowContext(ctx, `SELECT value FROM memory_metadata WHERE key = ?`, key).Scan(&v)
	if errors.Is(err, sql.ErrNoRows) {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	return v, true, nil
}

// SetMeta writes a key into memory_metadata.
func (d *DB) SetMeta(ctx context.Context, key, value string) error {
	return d.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx, `INSERT OR REPLACE INTO memory_metadata (key, value) VALUES (?, ?)`, key, value)
		return err
	})
}

func mergeMetadata(base, patch MemoryMetadata) MemoryMetadata {
	if patch.Source != "" {
		base.Source = patch.Source
	}
	if patch.Tags != nil {
		base.Tags = patch.Tags
	}
	if patch.Importance != 0 {
		base.Importance = patch.Importance
	}
	if patch.Durability != "" {
		base.Durability = patch.Durability
	}
	if patch.ExpiresAt != "" {
		base.ExpiresAt = patch.ExpiresAt
	}
	if patch.OriginAnchors != nil {
		base.OriginAnchors = patch.OriginAnchors
	}
	if patch.Extra != nil {
		if base.Extra == nil {
			base.Extra = map[string]any{}
		}
		for k, v := range patch.Extra {
			base.Extra[k] = v
		}
	}
	return DefaultMetadata(base)
}

type rowScanner interface {
	Scan(dest ...any) error
}

func scanMemory(s rowScanner) (*Memory, error) {
	var m Memory
	var metaRaw string
	var threadID, messageID, userID, agentID, projectID sql.NullString
	if err := s.Scan(
		&m.ID, &m.Content, &metaRaw,
		&threadID, &messageID, &userID, &agentID, &projectID,
		&m.CreatedAt, &m.UpdatedAt,
	); err != nil {
		return nil, err
	}
	m.Metadata = unmarshalMeta(metaRaw)
	m.ThreadID = threadID.String
	m.MessageID = messageID.String
	m.UserID = userID.String
	m.AgentID = agentID.String
	m.ProjectID = projectID.String
	return &m, nil
}

func scanMemories(rows *sql.Rows) ([]Memory, error) {
	out := []Memory{}
	for rows.Next() {
		m, err := scanMemory(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, *m)
	}
	return out, rows.Err()
}
