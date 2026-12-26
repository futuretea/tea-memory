package store

import (
	"encoding/binary"
	"encoding/json"
	"math"
)

// OriginAnchor records the original source message timestamp and IANA timezone.
type OriginAnchor struct {
	MessageID string `json:"messageId"`
	SentAt    string `json:"sentAt"`
	TimeZone  string `json:"timeZone"`
}

// MemoryMetadata holds structured and extensible per-memory metadata.
type MemoryMetadata struct {
	Source         string         `json:"source"`
	Tags           []string       `json:"tags"`
	Importance     float64        `json:"importance"`
	Durability     string         `json:"durability,omitempty"` // permanent | temporary
	ExpiresAt      string         `json:"expiresAt,omitempty"`
	AccessCount    int            `json:"accessCount"`
	LastAccessedAt string         `json:"lastAccessedAt,omitempty"`
	OriginAnchors  []OriginAnchor `json:"originAnchors,omitempty"`
	Extra          map[string]any `json:"extra,omitempty"`
}

// DefaultMetadata normalizes empty fields onto standard defaults.
func DefaultMetadata(m MemoryMetadata) MemoryMetadata {
	if m.Source == "" {
		m.Source = "manual"
	}
	if m.Tags == nil {
		m.Tags = []string{}
	}
	if m.Importance == 0 {
		m.Importance = 0.5
	}
	if m.Durability == "" {
		m.Durability = "permanent"
	}
	return m
}

// Memory is one row in the memories table.
type Memory struct {
	ID        string         `json:"id"`
	Content   string         `json:"content"`
	Metadata  MemoryMetadata `json:"metadata"`
	ThreadID  string         `json:"threadId,omitempty"`
	MessageID string         `json:"messageId,omitempty"`
	UserID    string         `json:"userId,omitempty"`
	AgentID   string         `json:"agentId,omitempty"`
	ProjectID string         `json:"projectId,omitempty"`
	CreatedAt string         `json:"createdAt"`
	UpdatedAt string         `json:"updatedAt"`
}

// ScoredMemory attaches a search similarity/rank score and optional project hint.
type ScoredMemory struct {
	Memory
	Score       float64 `json:"score"`
	ProjectSame *bool   `json:"projectSame,omitempty"`
}

// ArchiveEntry is one row in memory_archive.
type ArchiveEntry struct {
	ID                string         `json:"id"`
	OriginalID        string         `json:"originalId"`
	Content           string         `json:"content"`
	Metadata          MemoryMetadata `json:"metadata"`
	ThreadID          string         `json:"threadId,omitempty"`
	MessageID         string         `json:"messageId,omitempty"`
	UserID            string         `json:"userId,omitempty"`
	AgentID           string         `json:"agentId,omitempty"`
	ProjectID         string         `json:"projectId,omitempty"`
	OriginalCreatedAt string         `json:"originalCreatedAt"`
	OriginalUpdatedAt string         `json:"originalUpdatedAt"`
	ArchivedAt        string         `json:"archivedAt"`
	ArchivedReason    string         `json:"archivedReason"`
	ArchivedBy        string         `json:"archivedBy"`
	MergedInto        string         `json:"mergedInto,omitempty"`
}

// SleepRun is one row in memory_sleep_runs.
type SleepRun struct {
	ID                 string `json:"id"`
	StartedAt          string `json:"startedAt"`
	EndedAt            string `json:"endedAt,omitempty"`
	Status             string `json:"status"`
	Trigger            string `json:"trigger"`
	Examined           int    `json:"examined"`
	ArchivedExact      int    `json:"archivedExact"`
	ArchivedExpired    int    `json:"archivedExpired"`
	ArchivedOrphan     int    `json:"archivedOrphan"`
	ArchivedSimilarity int    `json:"archivedSimilarity"`
	ArchivedLLM        int    `json:"archivedLlm"`
	InputTokens        int    `json:"inputTokens"`
	OutputTokens       int    `json:"outputTokens"`
	Error              string `json:"error,omitempty"`
}

// ListFilter narrows memory listing queries.
type ListFilter struct {
	ThreadID  string
	UserID    string
	AgentID   string
	ProjectID string
	Limit     int
	Offset    int
}

// Stats summarizes stored memory counts.
type Stats struct {
	Total          int            `json:"total"`
	WithVectors    int            `json:"withVectors"`
	WithoutVectors int            `json:"withoutVectors"`
	ArchiveTotal   int            `json:"archiveTotal"`
	BySource       map[string]int `json:"bySource"`
	ByAgent        map[string]int `json:"byAgent,omitempty"`
	ByProject      map[string]int `json:"byProject,omitempty"`
}

// EncodeVector packs float32 values as little-endian IEEE-754 bytes.
func EncodeVector(v []float32) []byte {
	buf := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	return buf
}

// DecodeVector unpacks little-endian IEEE-754 bytes into float32 values.
func DecodeVector(b []byte) ([]float32, bool) {
	if len(b) == 0 || len(b)%4 != 0 {
		return nil, false
	}
	out := make([]float32, len(b)/4)
	return out, DecodeVectorInto(out, b)
}

// DecodeVectorInto decodes one packed vector into an exact-size destination.
func DecodeVectorInto(dst []float32, b []byte) bool {
	if len(dst) == 0 || len(b) != len(dst)*4 {
		return false
	}
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return true
}

func marshalMeta(m MemoryMetadata) (string, error) {
	b, err := json.Marshal(DefaultMetadata(m))
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func unmarshalMeta(raw string) MemoryMetadata {
	var m MemoryMetadata
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		return DefaultMetadata(MemoryMetadata{})
	}
	return DefaultMetadata(m)
}
