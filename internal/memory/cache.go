package memory

import (
	"cmp"
	"context"
	"database/sql"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/futuretea/tea-memory/internal/store"
)

type scoredID struct {
	id    string
	score float64
}

type errDimMismatch struct {
	stored int
	query  int
	mixed  bool
}

func (e *errDimMismatch) Error() string {
	if e.mixed {
		return fmt.Sprintf("vector dimension mismatch: stored embeddings have mixed dimensions (query=%d)", e.query)
	}
	return fmt.Sprintf("vector dimension mismatch: stored=%d query=%d", e.stored, e.query)
}

// embedCache keeps a contiguous flat float32 snapshot per DB handle so cosine
// searches avoid repeated SQLite blob decoding. On multi-connection file DBs it
// retains one dedicated read connection for PRAGMA data_version cross-process
// coherency; on single-connection DBs (e.g. :memory:) it borrows and releases
// the sole connection immediately to avoid pool starvation.
type embedCache struct {
	writeGen    atomic.Uint64
	mu          sync.Mutex
	conn        *sql.Conn
	dataVersion int64 // Only comparable on the same dedicated connection.
	snap        *embedSnapshot
}

type embedSnapshot struct {
	embedWatermark
	writeGen  uint64
	dim       int
	mixedDims bool
	ids       []string
	vecs      []float32 // flat: len == len(ids)*dim
}

func (c *embedCache) invalidate() {
	c.writeGen.Add(1)
}

func (c *embedCache) close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.resetConnLocked()
	c.snap = nil
}

func (c *embedCache) resetConnLocked() {
	if c.conn != nil {
		_ = c.conn.Close()
		c.conn = nil
		c.snap = nil
	}
}

func (c *embedCache) search(ctx context.Context, db *sql.DB, query []float32, threshold float64, limit int) ([]scoredID, error) {
	return c.searchHybrid(ctx, db, query, nil, 0, threshold, limit)
}

type embedWatermark struct {
	revision   int64
	count      int64
	maxUpdated string
	minDims    int
	maxDims    int
}

func readEmbedWatermark(ctx context.Context, tx *sql.Tx) (embedWatermark, error) {
	var wm embedWatermark
	err := tx.QueryRowContext(ctx, `
		SELECT COALESCE((SELECT value FROM memory_metadata WHERE key = 'embedding_revision'), '0'),
		       COUNT(*), COALESCE(MAX(updated_at), ''), COALESCE(MIN(dims), 0), COALESCE(MAX(dims), 0)
		FROM memory_embeddings`).Scan(&wm.revision, &wm.count, &wm.maxUpdated, &wm.minDims, &wm.maxDims)
	return wm, err
}

func (c *embedCache) searchHybrid(ctx context.Context, db *sql.DB, query []float32, lexHits []scoredID, lexWeight, threshold float64, limit int) ([]scoredID, error) {
	if len(query) == 0 || limit <= 0 {
		return []scoredID{}, nil
	}
	snap, err := c.load(ctx, db, len(query))
	if err != nil {
		return nil, err
	}
	if err := validateSnapshotForQuery(snap, len(query)); err != nil {
		return nil, err
	}
	if snap == nil || len(snap.ids) == 0 {
		return []scoredID{}, nil
	}
	return scoreSnapshotHybrid(snap, query, lexHits, lexWeight, threshold, limit), nil
}

func validateSnapshotForQuery(snap *embedSnapshot, queryDim int) error {
	if snap == nil {
		return nil
	}
	// Check mixedDims before len(snap.ids) == 0 so dim-mismatch lexical fallback always fires.
	if snap.mixedDims {
		return &errDimMismatch{stored: snap.dim, query: queryDim, mixed: true}
	}
	if len(snap.ids) == 0 {
		return nil
	}
	if snap.dim != queryDim {
		return &errDimMismatch{stored: snap.dim, query: queryDim}
	}
	return nil
}

func buildLexScoreMap(lexHits []scoredID, lexWeight float64) map[string]float64 {
	if len(lexHits) == 0 || lexWeight <= 0 {
		return nil
	}
	lexScores := make(map[string]float64, len(lexHits))
	for _, h := range lexHits {
		lexScores[h.id] = h.score
	}
	return lexScores
}

func scoreSnapshotHybrid(snap *embedSnapshot, query []float32, lexHits []scoredID, lexWeight, threshold float64, limit int) []scoredID {
	lexScores := buildLexScoreMap(lexHits, lexWeight)
	dim := snap.dim
	queryNormSq := sumSquares(query)
	hits := topHits{limit: limit, hits: make([]scoredID, 0, min(limit, len(snap.ids)))}
	for i, id := range snap.ids {
		s := cosineWithQueryNormSq(snap.vecs[i*dim:(i+1)*dim], query, queryNormSq)
		if math.IsNaN(s) {
			continue
		}
		if lex, ok := lexScores[id]; ok {
			// Consume the match even if the blended score misses the cutoff.
			delete(lexScores, id)
			if lex > 0 {
				s = max(s, 0) + lexWeight*lex
			}
		}
		if s >= threshold {
			hits.add(id, s)
		}
	}
	// Rescue in lexical order, including rows whose vector was unusable.
	if len(lexScores) > 0 {
		for _, h := range lexHits {
			score := lexWeight * h.score
			if _, ok := lexScores[h.id]; ok && score >= threshold {
				hits.add(h.id, score)
			}
		}
	}
	return hits.trim()
}

// topHits keeps a sorted prefix of the best limit hits after each trim.
// Pending hits can only raise the cutoff. Ties keep their original order.
type topHits struct {
	limit int
	hits  []scoredID
}

func (t *topHits) add(id string, score float64) {
	if len(t.hits) >= t.limit && score <= t.hits[t.limit-1].score {
		return
	}
	t.hits = append(t.hits, scoredID{id: id, score: score})
	if len(t.hits) == t.limit || len(t.hits) == 2*t.limit {
		t.trim()
	}
}

func (t *topHits) trim() []scoredID {
	slices.SortStableFunc(t.hits, func(a, b scoredID) int { return cmp.Compare(b.score, a.score) })
	if len(t.hits) > t.limit {
		t.hits = t.hits[:t.limit]
	}
	return t.hits
}

func (c *embedCache) acquireConnLocked(ctx context.Context, db *sql.DB) (*sql.Conn, bool, error) {
	if db.Stats().MaxOpenConnections == 1 {
		c.resetConnLocked()
		conn, err := db.Conn(ctx)
		if err != nil {
			return nil, true, err
		}
		return conn, true, nil
	}
	if c.conn == nil {
		conn, err := db.Conn(ctx)
		if err != nil {
			return nil, false, err
		}
		c.conn = conn
		c.snap = nil
	}
	return c.conn, false, nil
}

func (c *embedCache) load(ctx context.Context, db *sql.DB, queryDim int) (*embedSnapshot, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	conn, singleConn, err := c.acquireConnLocked(ctx, db)
	if err != nil {
		return nil, err
	}
	gen := c.writeGen.Load()
	var version int64
	if singleConn {
		defer conn.Close()
	} else {
		// Only other connections write this database. Sample before the read
		// transaction: a racing commit may cause a recheck, never a missed write.
		if err := conn.QueryRowContext(ctx, `PRAGMA data_version`).Scan(&version); err != nil {
			c.resetConnLocked()
			return nil, err
		}
		if c.snap != nil && c.snap.writeGen == gen && c.dataVersion == version {
			return c.snap, nil
		}
	}
	snap, err := c.loadSnapshotTxLocked(ctx, conn, gen, queryDim)
	if err != nil {
		c.resetConnLocked()
		return nil, err
	}
	c.snap, c.dataVersion = snap, version
	return snap, nil
}

func (c *embedCache) loadSnapshotTxLocked(ctx context.Context, conn *sql.Conn, gen uint64, queryDim int) (snap *embedSnapshot, err error) {
	// Read the watermark and any replacement vectors from the same snapshot.
	tx, err := conn.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil || snap == nil {
			_ = tx.Rollback()
			return
		}
		err = tx.Commit()
	}()
	wm, err := readEmbedWatermark(ctx, tx)
	if err != nil {
		return nil, err
	}
	if c.snap != nil && c.snap.writeGen == gen && c.snap.embedWatermark == wm {
		return c.snap, nil
	}
	if wm.count == 0 {
		return &embedSnapshot{embedWatermark: wm, writeGen: gen, dim: queryDim}, nil
	}
	return scanEmbedSnapshot(ctx, tx, wm, gen)
}

func scanEmbedSnapshot(ctx context.Context, tx *sql.Tx, wm embedWatermark, gen uint64) (*embedSnapshot, error) {
	rows, err := tx.QueryContext(ctx, `SELECT memory_id, dims, embedding FROM memory_embeddings ORDER BY rowid`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	snap := &embedSnapshot{
		embedWatermark: wm,
		writeGen:       gen,
		dim:            wm.minDims,
		mixedDims:      wm.minDims != wm.maxDims || wm.minDims <= 0,
		ids:            make([]string, 0, wm.count),
	}
	var id string
	var dim int
	var blob sql.RawBytes
	for rows.Next() {
		if err := rows.Scan(&id, &dim, &blob); err != nil {
			return nil, err
		}
		if snap.mixedDims {
			continue
		}
		// Size the buffer only after checking the stored dimension against a row.
		if snap.vecs == nil && len(blob)/4 == snap.dim && len(blob)%4 == 0 {
			snap.vecs = make([]float32, int(wm.count)*snap.dim)
		}
		// RawBytes expires on the next row. Retain only the decoded floats.
		start := len(snap.ids) * snap.dim
		if dim != snap.dim || snap.vecs == nil || !store.DecodeVectorInto(snap.vecs[start:start+snap.dim], blob) {
			snap.mixedDims = true
			continue
		}
		snap.ids = append(snap.ids, id)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if snap.mixedDims {
		snap.ids, snap.vecs = nil, nil
	}
	return snap, nil
}

func cosine(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return math.NaN()
	}
	return cosineWithQueryNormSq(a, b, sumSquares(b))
}

func cosineWithQueryNormSq(a, b []float32, nb float64) float64 {
	// Float32 products are exact in float64. Explicit rounding lets the CPU
	// issue multiplies independently of the running sums without reordering them.
	var dot, na float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += float64(x * y)
		na += float64(x * x)
	}
	if na == 0 || nb == 0 {
		return math.NaN()
	}
	return dot / math.Sqrt(na*nb)
}
