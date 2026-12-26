package store

import "database/sql"

type rowScanner interface {
	Scan(dest ...any) error
}

// memoryFields holds reusable scan destinations for columns that need decoding.
type memoryFields struct {
	metaRaw   string
	threadID  sql.NullString
	messageID sql.NullString
	userID    sql.NullString
	agentID   sql.NullString
	projectID sql.NullString
}

func scanMemory(s rowScanner) (*Memory, error) {
	var fields memoryFields
	var m Memory
	if err := fields.scan(s, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

func (f *memoryFields) scan(s rowScanner, m *Memory) error {
	if err := s.Scan(
		&m.ID, &m.Content, &f.metaRaw,
		&f.threadID, &f.messageID, &f.userID, &f.agentID, &f.projectID,
		&m.CreatedAt, &m.UpdatedAt,
	); err != nil {
		return err
	}
	m.Metadata = unmarshalMeta(f.metaRaw)
	m.ThreadID = f.threadID.String
	m.MessageID = f.messageID.String
	m.UserID = f.userID.String
	m.AgentID = f.agentID.String
	m.ProjectID = f.projectID.String
	return nil
}

func scanMemories(rows *sql.Rows, capacity int) ([]Memory, error) {
	out := make([]Memory, 0, capacity)
	var fields memoryFields
	var m Memory
	for rows.Next() {
		if err := fields.scan(rows, &m); err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}
