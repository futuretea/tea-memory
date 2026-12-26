package memory

import (
	"context"
	"database/sql"
	"errors"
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
	writeGen atomic.Uint64
	mu       sync.Mutex
	conn     *sql.Conn
	snap     *embedSnapshot
}

type embedSnapshot struct {
	dataVersion int64
	writeGen    uint64
	count       int64
	maxUpdated  string
	minDims     int
	maxDims     int
	dim         int
	mixedDims   bool
	ids         []string
	vecs        []float32 // flat: len == len(ids)*dim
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
	}
}

func (c *embedCache) search(ctx context.Context, db *sql.DB, query []float32, threshold float64, limit int) ([]scoredID, error) {
	return c.searchHybrid(ctx, db, query, nil, 0, threshold, limit)
}

type embedWatermark struct {
	dataVersion int64
	count       int64
	maxUpdated  string
	minDims     int
	maxDims     int
}

func (w embedWatermark) matches(snap *embedSnapshot, writeGen uint64) bool {
	return snap != nil &&
		snap.dataVersion == w.dataVersion &&
		snap.writeGen == writeGen &&
		snap.count == w.count &&
		snap.maxUpdated == w.maxUpdated &&
		snap.minDims == w.minDims &&
		snap.maxDims == w.maxDims
}

type queryRower interface {
	QueryRowContext(ctx context.Context, query string, args ...any) *sql.Row
}

func readEmbedWatermark(ctx context.Context, q queryRower) (embedWatermark, error) {
	var wm embedWatermark
	if err := q.QueryRowContext(ctx, `PRAGMA data_version`).Scan(&wm.dataVersion); err != nil {
		return embedWatermark{}, err
	}
	if err := q.QueryRowContext(ctx, `
		SELECT COUNT(*), COALESCE(MAX(updated_at), ''), COALESCE(MIN(dims), 0), COALESCE(MAX(dims), 0)
		FROM memory_embeddings`).Scan(&wm.count, &wm.maxUpdated, &wm.minDims, &wm.maxDims); err != nil {
		return embedWatermark{}, err
	}
	return wm, nil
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
	lexScores := buildLexScoreMap(lexHits, lexWeight)
	hits := scoreSnapshotHybrid(snap, query, lexHits, lexScores, lexWeight, threshold, limit)
	sortScoredIDsDesc(hits)
	if len(hits) > limit {
		hits = hits[:limit]
	}
	return hits, nil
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

func scoreSnapshotHybrid(snap *embedSnapshot, query []float32, lexHits []scoredID, lexScores map[string]float64, lexWeight, threshold float64, limit int) []scoredID {
	dim := snap.dim
	hits := make([]scoredID, 0, min(limit, len(snap.ids)))
	var seen map[string]struct{}
	if lexScores != nil {
		seen = make(map[string]struct{}, len(snap.ids))
	}
	for i, id := range snap.ids {
		s := cosine(snap.vecs[i*dim:(i+1)*dim], query)
		if math.IsNaN(s) {
			continue
		}
		if seen != nil {
			seen[id] = struct{}{}
			if lex := lexScores[id]; lex > 0 {
				if s < 0 {
					s = 0
				}
				s += lexWeight * lex
			}
		}
		if s >= threshold {
			hits = append(hits, scoredID{id: id, score: s})
		}
	}
	// Rescue unvectorized memories (pending background backfill) in deterministic lexical rank order.
	if seen != nil {
		hits = appendUnvectorizedLexHits(hits, seen, lexHits, lexWeight, threshold)
	}
	return hits
}

func appendUnvectorizedLexHits(hits []scoredID, seen map[string]struct{}, lexHits []scoredID, lexWeight, threshold float64) []scoredID {
	for _, h := range lexHits {
		if _, ok := seen[h.id]; ok {
			continue
		}
		if s := lexWeight * h.score; s >= threshold {
			hits = append(hits, scoredID{id: h.id, score: s})
		}
	}
	return hits
}

func sortScoredIDsDesc(hits []scoredID) {
	slices.SortStableFunc(hits, func(a, b scoredID) int {
		switch {
		case b.score > a.score:
			return 1
		case b.score < a.score:
			return -1
		default:
			return 0
		}
	})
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
	if singleConn {
		defer conn.Close()
	}
	dropIfPersistent := func() {
		if !singleConn {
			c.resetConnLocked()
		}
	}

	gen := c.writeGen.Load()
	wm, err := readEmbedWatermark(ctx, conn)
	if err != nil {
		dropIfPersistent()
		return nil, err
	}
	if wm.count == 0 {
		c.snap = nil
		return &embedSnapshot{dataVersion: wm.dataVersion, writeGen: gen, count: 0, dim: queryDim}, nil
	}
	if wm.matches(c.snap, gen) {
		return c.snap, nil
	}
	return c.loadSnapshotTxLocked(ctx, conn, gen, queryDim, dropIfPersistent)
}

func (c *embedCache) loadSnapshotTxLocked(ctx context.Context, conn *sql.Conn, gen uint64, queryDim int, dropIfPersistent func()) (*embedSnapshot, error) {
	// Read inside one snapshot transaction so watermark and rows belong to the same DB state.
	tx, err := conn.BeginTx(ctx, nil)
	if err != nil {
		dropIfPersistent()
		return nil, err
	}
	failed := true
	defer func() {
		// End the transaction while conn is still open so the underlying driver
		// connection is never returned to *sql.DB's pool with an open transaction.
		var txErr error
		if failed {
			txErr = tx.Rollback()
		} else {
			txErr = tx.Commit()
		}
		if txErr != nil && !errors.Is(txErr, sql.ErrTxDone) {
			failed = true
		}
		if failed {
			dropIfPersistent()
		}
	}()

	wm, err := readEmbedWatermark(ctx, tx)
	if err != nil {
		return nil, err
	}
	if wm.count == 0 {
		c.snap = nil
		failed = false
		return &embedSnapshot{dataVersion: wm.dataVersion, writeGen: gen, count: 0, dim: queryDim}, nil
	}
	snap, err := scanEmbedSnapshot(ctx, tx, wm, gen)
	if err != nil {
		return nil, err
	}
	c.snap = snap
	failed = false
	return snap, nil
}

func scanEmbedSnapshot(ctx context.Context, tx *sql.Tx, wm embedWatermark, writeGen uint64) (*embedSnapshot, error) {
	rows, err := tx.QueryContext(ctx, `SELECT memory_id, dims, embedding FROM memory_embeddings ORDER BY rowid`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	ids := make([]string, 0, int(wm.count))
	var vecs []float32
	storedDim := 0
	mixed := wm.minDims != wm.maxDims
	for rows.Next() {
		var id string
		var d int
		var blob []byte
		if err := rows.Scan(&id, &d, &blob); err != nil {
			return nil, err
		}
		v, ok := store.DecodeVector(blob)
		if !ok || len(v) == 0 {
			mixed = true
			continue
		}
		if storedDim == 0 {
			storedDim = len(v)
			vecs = make([]float32, 0, int(wm.count)*storedDim)
		}
		if len(v) != storedDim || len(v) != d {
			mixed = true
			continue
		}
		ids = append(ids, id)
		vecs = append(vecs, v...)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return &embedSnapshot{
		dataVersion: wm.dataVersion,
		writeGen:    writeGen,
		count:       wm.count,
		maxUpdated:  wm.maxUpdated,
		minDims:     wm.minDims,
		maxDims:     wm.maxDims,
		dim:         storedDim,
		mixedDims:   mixed,
		ids:         ids,
		vecs:        vecs,
	}, nil
}

func cosine(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return math.NaN()
	}
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return math.NaN()
	}
	return dot / math.Sqrt(na*nb)
}
