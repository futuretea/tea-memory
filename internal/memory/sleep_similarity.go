package memory

import (
	"context"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/futuretea/tea-memory/internal/store"
)

type unitVec struct {
	u          []float32
	p0, p1, p2 int
	s0, s1, s2 float64
}

func buildUnitVectors(rows []store.EmbeddingRow) []unitVec {
	units := make([]unitVec, len(rows))
	for i := range rows {
		raw := rows[i].Vec
		d := len(raw)
		if d == 0 {
			continue
		}
		var normSq float64
		for _, v := range raw {
			f := float64(v)
			normSq += f * f
		}
		if normSq == 0 {
			continue
		}
		inv := float32(1 / math.Sqrt(normSq))
		u := make([]float32, d)
		for k, v := range raw {
			u[k] = v * inv
		}
		uv := unitVec{u: u}
		if d >= 16 {
			p0, p1 := d/4, d/2
			p2 := p0 + p1
			uv.p0, uv.p1, uv.p2 = p0, p1, p2
			tail2 := sumSquares(u[p2:])
			tail1 := tail2 + sumSquares(u[p1:p2])
			tail0 := tail1 + sumSquares(u[p0:p1])
			uv.s0, uv.s1, uv.s2 = math.Sqrt(tail0), math.Sqrt(tail1), math.Sqrt(tail2)
		}
		units[i] = uv
	}
	return units
}

func sumSquares(xs []float32) float64 {
	var sum float64
	for _, v := range xs {
		f := float64(v)
		sum += f * f
	}
	return sum
}

func dotBlock(u1, u2 []float32, start, end int) float32 {
	var dot float32
	k := start
	for ; k+3 < end; k += 4 {
		dot += u1[k]*u2[k] + u1[k+1]*u2[k+1] + u1[k+2]*u2[k+2] + u1[k+3]*u2[k+3]
	}
	for ; k < end; k++ {
		dot += u1[k] * u2[k]
	}
	return dot
}

func pairPassesPruneBound(ui, uj unitVec, pruneLow float64) bool {
	if ui.p0 == 0 {
		return true
	}
	u1, u2, d := ui.u, uj.u, len(ui.u)
	dot := dotBlock(u1, u2, 0, ui.p0)
	if float64(dot)+ui.s0*uj.s0 < pruneLow {
		return false
	}
	dot += dotBlock(u1, u2, ui.p0, ui.p1)
	if float64(dot)+ui.s1*uj.s1 < pruneLow {
		return false
	}
	dot += dotBlock(u1, u2, ui.p1, ui.p2)
	if float64(dot)+ui.s2*uj.s2 < pruneLow {
		return false
	}
	dot += dotBlock(u1, u2, ui.p2, d)
	return float64(dot) >= pruneLow
}

func scanSimilarPairsWorker(rows []store.EmbeddingRow, units []unitVec, wid, workers int, low, pruneLow float64, isAborted func() bool, aborted *atomic.Bool) []simPair {
	n := len(rows)
	var local []simPair
	for i := wid; i < n; i += workers {
		if isAborted != nil && i%sleepYieldEvery == sleepYieldEvery-1 && isAborted() {
			aborted.Store(true)
			return nil
		}
		if aborted.Load() {
			return nil
		}
		ui := units[i]
		d := len(ui.u)
		if d == 0 {
			continue
		}
		for j := i + 1; j < n; j++ {
			uj := units[j]
			if len(uj.u) != d || !pairPassesPruneBound(ui, uj, pruneLow) {
				continue
			}
			sim := cosine(rows[i].Vec, rows[j].Vec)
			if math.IsNaN(sim) || sim < low {
				continue
			}
			local = append(local, simPair{i: i, j: j, a: rows[i].MemoryID, b: rows[j].MemoryID, sim: sim})
		}
	}
	return local
}

// findSimilarPairs finds all pairs (i < j) with exact cosine >= low in deterministic
// (i, j) order using pre-normalized unit vectors and exact 4-block Cauchy-Schwarz suffix
// norm pruning (zero false negatives) fanned out across worker goroutines.
func findSimilarPairs(rows []store.EmbeddingRow, low float64, isAborted func() bool) ([]simPair, error) {
	units := buildUnitVectors(rows)
	pruneLow := low - 1e-5
	workers := min(max(runtime.GOMAXPROCS(0), 1), 8)
	if len(rows) < 64 {
		workers = 1
	}
	partPairs := make([][]simPair, workers)
	var aborted atomic.Bool
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			partPairs[wid] = scanSimilarPairsWorker(rows, units, wid, workers, low, pruneLow, isAborted, &aborted)
		}(w)
	}
	wg.Wait()
	if aborted.Load() || (isAborted != nil && isAborted()) {
		return nil, errSleepCancelled
	}
	var pairs []simPair
	for _, pp := range partPairs {
		pairs = append(pairs, pp...)
	}
	if workers > 1 && len(pairs) > 1 {
		sort.Slice(pairs, func(a, b int) bool {
			if pairs[a].i != pairs[b].i {
				return pairs[a].i < pairs[b].i
			}
			return pairs[a].j < pairs[b].j
		})
	}
	return pairs, nil
}

// nearDuplicates selects conservative pair-wise merges where losers are directly
// above the similarity merge threshold with the kept higher-ranked survivor.
func nearDuplicates(cluster, ranked []store.Memory, dup func(a, b string) bool) (merges []nearDuplicate, rest []store.Memory) {
	gone := map[string]bool{}
	for i, keep := range ranked {
		if gone[keep.ID] {
			continue
		}
		d := nearDuplicate{keep: keep}
		for _, m := range ranked[i+1:] {
			if !gone[m.ID] && dup(keep.ID, m.ID) {
				d.losers = append(d.losers, m)
			}
		}
		if len(d.losers) == 0 {
			continue
		}
		for _, m := range d.losers {
			gone[m.ID] = true
		}
		merges = append(merges, d)
	}
	for _, m := range cluster {
		if !gone[m.ID] {
			rest = append(rest, m)
		}
	}
	return merges, rest
}

// splitCluster breaks oversized clusters (> limit) by greedily uniting closest pairs
// first until the next union would exceed limit.
func splitCluster(pairs []simPair, limit int) (groups [][]string, bound float64) {
	sorted := append([]simPair(nil), pairs...)
	sort.SliceStable(sorted, func(a, b int) bool { return sorted[a].sim > sorted[b].sim })
	parent, size := map[string]string{}, map[string]int{}
	find := func(x string) string {
		if _, ok := parent[x]; !ok {
			parent[x], size[x] = x, 1
		}
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	var order []string
	seen := map[string]bool{}
	for _, p := range sorted {
		ra, rb := find(p.a), find(p.b)
		if ra != rb {
			if size[ra]+size[rb] > limit {
				break
			}
			parent[ra] = rb
			size[rb] += size[ra]
		}
		bound = p.sim
		for _, id := range []string{p.a, p.b} {
			if !seen[id] {
				seen[id] = true
				order = append(order, id)
			}
		}
	}
	at := map[string]int{}
	for _, id := range order {
		root := find(id)
		g, ok := at[root]
		if !ok {
			g = len(groups)
			at[root] = g
			groups = append(groups, nil)
		}
		groups[g] = append(groups[g], id)
	}
	return groups, bound
}

type simCluster struct {
	ids   []string
	seen  map[string]bool
	pairs []simPair
}

func filterIsolatedPairs(pairs []simPair, memMap map[string]store.Memory) []simPair {
	kept := pairs[:0]
	for _, p := range pairs {
		ma, okA := memMap[p.a]
		mb, okB := memMap[p.b]
		if !okA || !okB {
			continue
		}
		if ma.AgentID != mb.AgentID || !strings.EqualFold(ma.ProjectID, mb.ProjectID) {
			continue
		}
		kept = append(kept, p)
	}
	return kept
}

func buildSimClusters(pairs []simPair) []*simCluster {
	parent := map[string]string{}
	find := func(x string) string {
		p := x
		for parent[p] != "" && parent[p] != p {
			p = parent[p]
		}
		for cur := x; cur != p; {
			next := parent[cur]
			parent[cur] = p
			cur = next
		}
		return p
	}
	for _, p := range pairs {
		ra, rb := find(p.a), find(p.b)
		if ra != rb {
			parent[ra] = rb
		}
	}
	var order []*simCluster
	byRoot := map[string]*simCluster{}
	for _, p := range pairs {
		root := find(p.a)
		c := byRoot[root]
		if c == nil {
			c = &simCluster{seen: map[string]bool{}}
			byRoot[root] = c
			order = append(order, c)
		}
		for _, id := range []string{p.a, p.b} {
			if !c.seen[id] {
				c.seen[id] = true
				c.ids = append(c.ids, id)
			}
		}
		c.pairs = append(c.pairs, p)
	}
	return order
}

func collectLiveMemories(ids []string, memMap map[string]store.Memory) []store.Memory {
	out := make([]store.Memory, 0, len(ids))
	for _, id := range ids {
		if m, ok := memMap[id]; ok {
			out = append(out, m)
		}
	}
	return out
}

func (s *Service) processSimCluster(ctx context.Context, rc *sleepRunCtx, c *simCluster, memMap map[string]store.Memory, threshold float64) error {
	mems := collectLiveMemories(c.ids, memMap)
	if len(mems) < 2 {
		return nil
	}
	if len(mems) > sleepMaxClusterSize {
		groups, _ := splitCluster(c.pairs, sleepMaxClusterSize)
		for _, ids := range groups {
			if rc.tok.isAborted() || ctx.Err() != nil {
				return errSleepCancelled
			}
			if err := s.sleepLayer3Batches(ctx, rc, collectLiveMemories(ids, memMap)); err != nil {
				return err
			}
		}
		return nil
	}

	dup := map[[2]string]bool{}
	for _, p := range c.pairs {
		if p.sim >= threshold {
			dup[[2]string{p.a, p.b}] = true
			dup[[2]string{p.b, p.a}] = true
		}
	}
	if len(dup) > 0 && !RequiresTemporalMediation(mems) {
		ranked := sortMemoriesByRank(mems, false)
		merges, rest := nearDuplicates(mems, ranked, func(a, b string) bool { return dup[[2]string{a, b}] })
		for _, d := range merges {
			n, err := s.sleepArchive(ctx, rc, d.losers, "similarity_merge", d.keep.ID)
			if err != nil {
				return err
			}
			rc.simMerged += n
		}
		mems = rest
	}
	return s.sleepLayer3Batches(ctx, rc, mems)
}

func (s *Service) loadActiveNamespaceData(ctx context.Context, rc *sleepRunCtx, userID string) ([]store.EmbeddingRow, map[string]store.Memory, error) {
	rawRows, err := s.DB.ListEmbeddingsForNamespace(ctx, userID)
	if err != nil {
		return nil, nil, err
	}
	rows := rawRows
	if rc.dry && len(rc.dryArchived) > 0 {
		rows = make([]store.EmbeddingRow, 0, len(rawRows))
		for _, r := range rawRows {
			if !rc.dryArchived[r.MemoryID] {
				rows = append(rows, r)
			}
		}
	}
	rc.examined += len(rows)
	if len(rows) < 2 {
		return rows, nil, nil
	}
	nsMems, err := s.DB.ListMemoriesForNamespace(ctx, userID)
	if err != nil {
		return nil, nil, err
	}
	memMap := make(map[string]store.Memory, len(nsMems))
	for _, m := range nsMems {
		if !rc.dry || !rc.dryArchived[m.ID] {
			memMap[m.ID] = m
		}
	}
	return rows, memMap, nil
}

func (s *Service) sleepSimilarityLayer(ctx context.Context, rc *sleepRunCtx, userID string) error {
	rows, memMap, err := s.loadActiveNamespaceData(ctx, rc, userID)
	if err != nil || len(rows) < 2 {
		return err
	}
	low := rc.settings.LLMMergeLow
	if low <= 0 {
		low = 0.75
	}
	pairs, err := findSimilarPairs(rows, low, rc.tok.isAborted)
	if err != nil {
		return err
	}
	// Preserve strict agent and project isolation: never cluster across agents or projects.
	pairs = filterIsolatedPairs(pairs, memMap)
	if len(pairs) == 0 {
		return nil
	}

	threshold := rc.settings.SimilarityMergeThreshold
	if threshold <= 0 {
		threshold = 0.95
	}
	for _, c := range buildSimClusters(pairs) {
		if rc.tok.isAborted() || ctx.Err() != nil {
			return errSleepCancelled
		}
		if err := s.processSimCluster(ctx, rc, c, memMap, threshold); err != nil {
			return err
		}
	}
	return nil
}
