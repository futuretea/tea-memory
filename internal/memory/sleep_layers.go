package memory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"sort"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/store"
)

func (s *Service) runSleepLayers(ctx context.Context, rc *sleepRunCtx) error {
	if err := s.sleepLayer1Exact(ctx, rc); err != nil {
		return err
	}
	if rc.tok.isAborted() || ctx.Err() != nil {
		return errSleepCancelled
	}
	if err := s.sleepLayer1Expired(ctx, rc); err != nil {
		return err
	}
	if rc.tok.isAborted() || ctx.Err() != nil {
		return errSleepCancelled
	}
	namespaces, err := s.DB.ListDistinctUserIDs(ctx)
	if err != nil {
		return err
	}
	for _, ns := range namespaces {
		if rc.tok.isAborted() || ctx.Err() != nil {
			return errSleepCancelled
		}
		if err := s.sleepSimilarityLayer(ctx, rc, ns); err != nil {
			return err
		}
	}
	if rc.dry {
		return nil
	}
	retentionDays := rc.settings.ArchiveRetentionDays
	if retentionDays <= 0 {
		retentionDays = 30
	}
	cutoff := FormatISO(s.sleepNow().Add(-time.Duration(retentionDays) * 24 * time.Hour))
	if _, err := s.DB.PurgeArchiveBefore(ctx, cutoff); err != nil {
		return err
	}
	return nil
}

func (s *Service) sleepLayer1Exact(ctx context.Context, rc *sleepRunCtx) error {
	all, err := s.DB.ListAllMemories(ctx)
	if err != nil {
		return err
	}
	var keys []string
	buckets := map[string][]store.Memory{}
	for _, m := range all {
		normText := normalizeMemoryContent(m.Content)
		if normText == "" {
			continue
		}
		keyParts := []string{normText, TemporalDuplicateIdentity(m), m.AgentID, strings.ToLower(m.ProjectID)}
		if !rc.settings.DedupAcrossUserIDs {
			keyParts = append(keyParts, m.UserID)
		}
		b, _ := json.Marshal(keyParts)
		k := string(b)
		if _, ok := buckets[k]; !ok {
			keys = append(keys, k)
		}
		buckets[k] = append(buckets[k], m)
	}
	for _, k := range keys {
		arr := buckets[k]
		if len(arr) < 2 {
			continue
		}
		sorted := sortMemoriesByRank(arr, true)
		survivor := sorted[0].ID
		n, err := s.sleepArchive(ctx, rc, sorted[1:], "exact_dup", survivor)
		if err != nil {
			return err
		}
		rc.exact += n
	}
	return nil
}

func (s *Service) sleepLayer1Expired(ctx context.Context, rc *sleepRunCtx) error {
	all, err := s.DB.ListAllMemories(ctx)
	if err != nil {
		return err
	}
	now := s.sleepNow()
	ttlDays := rc.settings.TemporaryTTLDays
	if ttlDays <= 0 {
		ttlDays = 30
	}
	ttl := time.Duration(ttlDays) * 24 * time.Hour

	var expired []store.Memory
	for _, m := range all {
		if rc.dry && rc.dryArchived[m.ID] {
			continue
		}
		if m.Metadata.Durability != "temporary" {
			continue
		}
		if m.Metadata.ExpiresAt != "" {
			if exp, ok := ParseTimestamp(m.Metadata.ExpiresAt); ok && exp.Before(now) {
				expired = append(expired, m)
				continue
			}
		}
		if created, ok := ParseTimestamp(m.CreatedAt); ok {
			if now.Sub(created) > ttl && m.Metadata.AccessCount == 0 {
				expired = append(expired, m)
			}
		}
	}
	if len(expired) == 0 {
		return nil
	}
	n, err := s.sleepArchive(ctx, rc, expired, "expired", "")
	if err != nil {
		return err
	}
	rc.expired += n
	return nil
}

func (s *Service) sleepArchive(ctx context.Context, rc *sleepRunCtx, mems []store.Memory, reason, mergedInto string) (int, error) {
	if len(mems) == 0 {
		return 0, nil
	}
	if rc.dry {
		for _, m := range mems {
			rc.dryArchived[m.ID] = true
			rc.proposals = append(rc.proposals, ArchiveProposal{
				ID:         m.ID,
				Content:    m.Content,
				Reason:     reason,
				MergedInto: mergedInto,
			})
		}
		return len(mems), nil
	}
	ids := make([]string, len(mems))
	for i, m := range mems {
		ids[i] = m.ID
	}
	n, err := s.DB.ArchiveMemories(ctx, ids, reason, rc.runID, mergedInto)
	if n > 0 {
		s.cache.invalidate()
	}
	return n, err
}

func (s *Service) sleepLayer3Batches(ctx context.Context, rc *sleepRunCtx, cluster []store.Memory) error {
	if len(cluster) < 2 || !rc.settings.LLMEnabled || s.LLM == nil || s.LLM.ConfiguredModel() == "" {
		return nil
	}
	batchSize := rc.settings.LLMBatchSize
	if batchSize <= 0 {
		batchSize = 20
	}
	if len(cluster) <= batchSize {
		return s.sleepLayer3Merge(ctx, rc, cluster)
	}
	sorted := append([]store.Memory(nil), cluster...)
	sort.SliceStable(sorted, func(i, j int) bool {
		return sorted[i].UpdatedAt > sorted[j].UpdatedAt
	})
	for i := 0; i < len(sorted); i += batchSize {
		if rc.tok.isAborted() || ctx.Err() != nil {
			return errSleepCancelled
		}
		hi := min(i+batchSize, len(sorted))
		if hi-i < 2 {
			continue
		}
		if err := s.sleepLayer3Merge(ctx, rc, sorted[i:hi]); err != nil {
			return err
		}
	}
	return nil
}

func (s *Service) sleepLayer3Merge(ctx context.Context, rc *sleepRunCtx, cluster []store.Memory) error {
	resp, err := s.LLM.Complete(ctx, llm.Request{
		System: layer3MergeSystemPrompt,
		Prompt: s.buildLayer3Prompt(ctx, rc, cluster),
	})
	if err != nil {
		if rc.tok.isAborted() || errors.Is(err, context.Canceled) {
			return errSleepCancelled
		}
		if !errors.Is(err, llm.ErrNoModel) {
			log.Printf("[MemorySleep] Layer 3 LLM call failed: %v", err)
		}
		return nil
	}
	rc.inTokens += resp.Usage.InputTokens
	rc.outTokens += resp.Usage.OutputTokens

	deleteIDs, synth := parseMergeResponse(resp.Text, cluster)
	if len(deleteIDs) == 0 && len(synth) == 0 {
		return nil
	}
	remaining, toArchive := partitionMergeCluster(cluster, deleteIDs)
	// Safety guard: never wipe an entire cluster without producing at least one synthesized memory.
	if len(remaining) == 0 && len(synth) == 0 {
		log.Printf("[MemorySleep] Layer 3 attempted to delete entire cluster without synthesis; aborting cluster merge")
		return nil
	}

	// Derive synthesis provenance strictly from archived sources (falling back to cluster only when no deletes).
	sources := toArchive
	if len(sources) == 0 {
		sources = cluster
	}
	synthesizedIDs, ok := s.createLayer3Syntheses(ctx, rc, sources, synth)
	if !ok {
		return nil
	}
	survivor := pickMergeSurvivor(synthesizedIDs, remaining)
	n, err := s.sleepArchive(ctx, rc, toArchive, "llm_merge", survivor)
	if err != nil {
		return err
	}
	rc.llmMerged += n
	return nil
}

func (s *Service) buildLayer3Prompt(ctx context.Context, rc *sleepRunCtx, cluster []store.Memory) string {
	lines := make([]string, len(cluster))
	contents := make([]string, len(cluster))
	for i, m := range cluster {
		contents[i] = m.Content
		lines[i] = `- id: "` + m.ID + `", content: "` + m.Content + `" ` + FormatTemporalContext(m.CreatedAt, m.Metadata.OriginAnchors)
	}
	prompt := "Cluster of related memories:\n" + strings.Join(lines, "\n")
	// Prefer the cluster's own CJK language so English clusters stay English; fall back to cached store majority.
	lang := DominantLanguage(contents)
	if lang == "" && !hasSubstantialLatin(contents) {
		if !rc.storeLangLoaded {
			rc.storeLang = s.StoredMemoriesLanguage(ctx)
			rc.storeLangLoaded = true
		}
		lang = rc.storeLang
	}
	if lang != "" {
		prompt += "\n\nLANGUAGE: The memories in this cluster are written in " + lang + ". Write every synthesis in " + lang + ", keeping names, code, file paths and product names as they are."
	}
	return prompt
}

func partitionMergeCluster(cluster []store.Memory, deleteIDs []string) (remaining, toArchive []store.Memory) {
	delSet := make(map[string]bool, len(deleteIDs))
	for _, id := range deleteIDs {
		delSet[id] = true
	}
	for _, m := range cluster {
		if delSet[m.ID] {
			toArchive = append(toArchive, m)
		} else {
			remaining = append(remaining, m)
		}
	}
	return remaining, toArchive
}

func (s *Service) createLayer3Syntheses(ctx context.Context, rc *sleepRunCtx, sources []store.Memory, synth []synthItem) ([]string, bool) {
	if len(synth) == 0 {
		return nil, true
	}
	if rc.dry {
		sourceIDs := make([]string, len(sources))
		for i, m := range sources {
			sourceIDs[i] = m.ID
		}
		var previewIDs []string
		for _, it := range synth {
			rc.previewN++
			previewIDs = append(previewIDs, fmt.Sprintf("preview-%d", rc.previewN))
			rc.synths = append(rc.synths, SynthesisProposal{
				Content:    it.Content,
				Durability: it.Durability,
				SourceIDs:  sourceIDs,
			})
		}
		return previewIDs, true
	}

	rep := sortMemoriesByRank(sources, false)[0]
	var synthesizedIDs []string
	for _, it := range synth {
		cr, cerr := s.Create(ctx, store.CreateInput{
			Content:   it.Content,
			Metadata:  buildSynthesisMetadata(sources, rep, it.Durability),
			ThreadID:  rep.ThreadID,
			MessageID: rep.MessageID,
			UserID:    rep.UserID,
			AgentID:   rep.AgentID,
			ProjectID: rep.ProjectID,
		})
		if cerr != nil {
			log.Printf("[MemorySleep] Synthesis create failed: %v", cerr)
			continue
		}
		synthesizedIDs = append(synthesizedIDs, cr.Memory.ID)
	}
	// Lossless guard: if any requested synthesis failed, roll back partial syntheses and keep originals intact.
	if len(synthesizedIDs) < len(synth) {
		for _, sid := range synthesizedIDs {
			_ = s.Delete(context.Background(), sid)
		}
		log.Printf("[MemorySleep] %d/%d syntheses failed; rolled back partial inserts and preserved originals", len(synth)-len(synthesizedIDs), len(synth))
		return nil, false
	}
	return synthesizedIDs, true
}

func pickMergeSurvivor(synthesizedIDs []string, remaining []store.Memory) string {
	if len(synthesizedIDs) > 0 {
		return synthesizedIDs[0]
	}
	if len(remaining) > 0 {
		return sortMemoriesByRank(remaining, false)[0].ID
	}
	return ""
}

func hasSubstantialLatin(contents []string) bool {
	letters := 0
	for _, c := range contents {
		for _, r := range c {
			if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') {
				letters++
				if letters >= 12 {
					return true
				}
			}
		}
	}
	return false
}
