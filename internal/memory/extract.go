package memory

import (
	"context"
	"errors"
	"log"
	"strconv"
	"strings"
	"time"

	"github.com/futuretea/tea-memory/internal/llm"
	"github.com/futuretea/tea-memory/internal/redact"
	"github.com/futuretea/tea-memory/internal/store"
)

// TurnMessage represents one conversation turn message supplied for after-turn extraction.
type TurnMessage struct {
	Role     string `json:"role"`
	ID       string `json:"id,omitempty"`
	Content  string `json:"content"`
	SentAt   string `json:"sentAt,omitempty"`
	TimeZone string `json:"timeZone,omitempty"`
	Summary  bool   `json:"summary,omitempty"`
}

// ExtractRequest provides conversation messages and isolation metadata for after-turn extraction.
type ExtractRequest struct {
	Messages       []TurnMessage `json:"messages"`
	ThreadID       string        `json:"threadId,omitempty"`
	MessageID      string        `json:"messageId,omitempty"`
	UserID         string        `json:"userId,omitempty"`
	AgentID        string        `json:"agentId,omitempty"`
	ProjectID      string        `json:"projectId,omitempty"`
	ProjectAliases []string      `json:"projectAliases,omitempty"`
	TimeZone       string        `json:"timeZone,omitempty"`
	Auto           bool          `json:"auto,omitempty"` // when true, honors cfg.Memory.Enabled && AutoSummarize
}

// ExtractedMemory identifies one memory created or deleted during after-turn extraction.
type ExtractedMemory struct {
	ID         string `json:"id"`
	Content    string `json:"content"`
	Durability string `json:"durability,omitempty"`
}

// ExtractResult summarizes what after-turn extraction created, deleted, or skipped.
type ExtractResult struct {
	Created   []ExtractedMemory `json:"created"`
	Deleted   []ExtractedMemory `json:"deleted"`
	UsedModel string            `json:"usedModel,omitempty"`
	Language  string            `json:"language,omitempty"`
	Skipped   string            `json:"skipped,omitempty"`
}

type memoryOp struct {
	Operation  string
	Content    string
	Durability string
}

// Extract analyzes the latest conversation turns, performs explicit forget deletions,
// stores genuinely new memories after two-stage LLM deduplication, and cleans up
// superseded temporary memories.
func (s *Service) Extract(ctx context.Context, req ExtractRequest) (*ExtractResult, error) {
	res := &ExtractResult{
		Created: []ExtractedMemory{},
		Deleted: []ExtractedMemory{},
	}
	model, skipReason := s.prepareExtractRequest(req)
	if skipReason != "" {
		res.UsedModel = model
		res.Skipped = skipReason
		return res, nil
	}
	res.UsedModel = model

	recent := extractionWindow(req.Messages)
	s.backfillBeforeExtract(ctx)

	lang := s.detectExtractLanguage(ctx, recent, req.Messages)
	res.Language = lang
	conversation := formatRedactedConversation(recent)

	llmResp, err := s.completeExtractLLM(ctx, model, lang, conversation)
	if err != nil {
		if errors.Is(err, llm.ErrNoModel) {
			res.Skipped = "no LLM model configured"
			return res, nil
		}
		return nil, err
	}

	ops := parseExtractionOps(llmResp.Text)
	s.applyExtractionOps(ctx, req, ops, AnchorsFromMessages(recent), res)

	// 3. Clean up expired or superseded temporary memories related to this conversation.
	cleaned, err := s.runTemporaryCleanup(ctx, req, conversation, resolveLocation(req.TimeZone))
	if err != nil {
		log.Printf("[Memory] Temporary memory cleanup failed: %v", err)
	} else {
		res.Deleted = append(res.Deleted, cleaned...)
	}
	return res, nil
}

// Keep recent context unless the tail would split the latest exchange.
// CLI and HTTP callers can supply progress or tool events even after the answer.
func extractionWindow(messages []TurnMessage) []TurnMessage {
	const limit = 4
	if len(messages) <= limit {
		return messages
	}
	start := len(messages) - limit
	answer := -1
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		if m.Summary || strings.TrimSpace(m.Content) == "" {
			continue
		}
		if m.Role == "user" {
			if i < start && answer >= 0 {
				return []TurnMessage{m, messages[answer]}
			}
			break
		}
		if m.Role == "assistant" && answer < 0 {
			answer = i
		}
	}
	return messages[start:]
}

func (s *Service) prepareExtractRequest(req ExtractRequest) (model, skipReason string) {
	cfg := s.currentConfig()
	if req.Auto && cfg != nil && (!cfg.Memory.Enabled || !cfg.Memory.AutoSummarize) {
		return "", "memory auto-summarize disabled"
	}
	if s.LLM == nil {
		return "", "no LLM model configured"
	}
	model = s.LLM.ConfiguredModel()
	if model == "" {
		return "", "no LLM model configured"
	}
	if len(req.Messages) < 2 {
		return model, "not enough messages (need at least 2)"
	}
	return model, ""
}

func (s *Service) backfillBeforeExtract(ctx context.Context) {
	// If an embedder is ready, backfill previously vectorless memories so they participate in dedup.
	if s.Embedder != nil {
		if _, err := s.Embedder.Resolve(); err == nil {
			s.FillVectors(ctx)
		}
	}
}

func (s *Service) detectExtractLanguage(ctx context.Context, recent, all []TurnMessage) string {
	// Lock extraction language: recent user messages -> full conversation user messages -> stored store majority.
	if lang := DetectLanguage(joinUserText(recent)); lang != "" {
		return lang
	}
	if lang := DetectLanguage(joinUserText(all)); lang != "" {
		return lang
	}
	return s.StoredMemoriesLanguage(ctx)
}

func formatRedactedConversation(recent []TurnMessage) string {
	lines := make([]string, len(recent))
	for i, m := range recent {
		lines[i] = m.Role + ": " + redact.Text(m.Content)
	}
	return strings.Join(lines, "\n\n")
}

func (s *Service) applyExtractionOps(ctx context.Context, req ExtractRequest, ops []memoryOp, anchors []store.OriginAnchor, res *ExtractResult) {
	// 1. Execute explicit forget / delete operations first.
	for _, op := range ops {
		if op.Operation != "delete" || strings.TrimSpace(op.Content) == "" {
			continue
		}
		deleted, err := s.runDeleteOp(ctx, req, op.Content)
		if err != nil {
			log.Printf("[Memory] Extract delete op failed: %v", err)
			continue
		}
		res.Deleted = append(res.Deleted, deleted...)
	}

	// 2. Execute ADD operations with two-stage semantic + LLM deduplication.
	for _, op := range ops {
		if op.Operation != "add" || strings.TrimSpace(op.Content) == "" {
			continue
		}
		created, err := s.runAddOp(ctx, req, op, anchors)
		if err != nil {
			log.Printf("[Memory] Extract add op failed: %v", err)
			continue
		}
		if created != nil {
			res.Created = append(res.Created, *created)
		}
	}
}

func (s *Service) completeExtractLLM(ctx context.Context, model, lang, conversation string) (*llm.Response, error) {
	resp, err := s.LLM.Complete(ctx, llm.Request{
		System: memorySummarizationPrompt + LanguageHintLine(lang),
		Prompt: "Extract memories from this conversation:\n\n" + conversation,
	})
	if err != nil {
		if !errors.Is(err, llm.ErrNoModel) && !errors.Is(err, context.Canceled) {
			s.extractHealth.recordFailure(model, err)
		}
		return nil, err
	}
	s.extractHealth.recordSuccess()
	return resp, nil
}

// filterProjectScope restricts extraction candidates so a turn in project B never
// deletes or deduplicates against memories scoped to another project A.
func filterProjectScope(results []store.ScoredMemory, currentProject string, aliases []string, limit int) []store.ScoredMemory {
	if !hasProjectScope(currentProject, aliases) {
		if limit > 0 && len(results) > limit {
			return results[:limit]
		}
		return results
	}
	out := make([]store.ScoredMemory, 0, len(results))
	for _, m := range results {
		if m.ProjectID == "" || matchesProject(m.ProjectID, currentProject, aliases) {
			out = append(out, m)
			if limit > 0 && len(out) >= limit {
				break
			}
		}
	}
	return out
}

func projectScopeTag(projectID string) string {
	if projectID == "" {
		return "[global]"
	}
	return "[project:" + projectID + "]"
}

func (s *Service) runDeleteOp(ctx context.Context, req ExtractRequest, query string) ([]ExtractedMemory, error) {
	noAccess := false
	noRewrite := false
	var userIDs []string
	if req.UserID != "" {
		userIDs = []string{req.UserID}
	}
	sr, err := s.Search(ctx, SearchRequest{
		Query:          query,
		Limit:          20,
		Threshold:      0,
		UserIDs:        userIDs,
		AgentID:        req.AgentID,
		ProjectID:      req.ProjectID,
		ProjectAliases: req.ProjectAliases,
		RecordAccess:   &noAccess,
		RewriteQuery:   &noRewrite,
	})
	if err != nil {
		return nil, err
	}
	candidates := filterProjectScope(sr.Results, req.ProjectID, req.ProjectAliases, 10)
	if len(candidates) == 0 {
		return nil, nil
	}

	lines := make([]string, len(candidates))
	for i, m := range candidates {
		tag := "[permanent]"
		if m.Metadata.Durability == "temporary" {
			tag = "[temporary]"
		}
		lines[i] = strconv.Itoa(i+1) + ". " + tag + " " + projectScopeTag(m.ProjectID) + " " + m.Content
	}
	prompt := "The user wants to delete memories about: \"" + redact.Text(query) + "\"\n\n" +
		"Here are the candidate memories from the database:\n" + strings.Join(lines, "\n") +
		"\n\nWhich memories should be deleted? Respond with ONLY a JSON array of the numbers (1-indexed) of memories that should be deleted.\n" +
		"If none should be deleted, respond with [].\nExample response: [1, 3, 5] or []\n\n" +
		"Be precise - only select memories that truly match what the user wants to delete."

	resp, err := s.LLM.Complete(ctx, llm.Request{Prompt: prompt})
	if err != nil {
		return nil, err
	}
	indices := parseIntArray(resp.Text)
	seen := map[string]bool{}
	var deleted []ExtractedMemory
	for _, idx := range indices {
		if idx < 1 || idx > len(candidates) {
			continue
		}
		cand := candidates[idx-1]
		if seen[cand.ID] {
			continue
		}
		seen[cand.ID] = true
		if err := s.Delete(ctx, cand.ID); err != nil {
			continue
		}
		deleted = append(deleted, ExtractedMemory{ID: cand.ID, Content: cand.Content, Durability: cand.Metadata.Durability})
	}
	return deleted, nil
}

func (s *Service) runAddOp(ctx context.Context, req ExtractRequest, op memoryOp, anchors []store.OriginAnchor) (*ExtractedMemory, error) {
	safeContent := strings.TrimSpace(redact.Text(op.Content))
	if safeContent == "" {
		return nil, nil
	}
	noAccess := false
	noRewrite := false
	var userIDs []string
	if req.UserID != "" {
		userIDs = []string{req.UserID}
	}

	// Stage 1: retrieve up to 5 similar candidates within current project + global scope.
	sr, err := s.Search(ctx, SearchRequest{
		Query:          safeContent,
		Limit:          15,
		Threshold:      0.3,
		UserIDs:        userIDs,
		AgentID:        req.AgentID,
		ProjectID:      req.ProjectID,
		ProjectAliases: req.ProjectAliases,
		RecordAccess:   &noAccess,
		RewriteQuery:   &noRewrite,
	})
	if err != nil {
		return nil, err
	}
	candidates := filterProjectScope(sr.Results, req.ProjectID, req.ProjectAliases, 5)

	// Stage 2: LLM semantic deduplication judgment (fails open on transient LLM/parse error).
	if len(candidates) > 0 && s.isSemanticDuplicate(ctx, req.ProjectID, safeContent, anchors, candidates) {
		return nil, nil
	}

	dur := op.Durability
	if dur != "temporary" {
		dur = "permanent"
	}
	cr, err := s.Create(ctx, store.CreateInput{
		Content:   safeContent,
		ThreadID:  req.ThreadID,
		MessageID: req.MessageID,
		UserID:    req.UserID,
		AgentID:   req.AgentID,
		ProjectID: req.ProjectID,
		Metadata: store.MemoryMetadata{
			Source:        "auto",
			Tags:          []string{"conversation-summary"},
			Durability:    dur,
			OriginAnchors: anchors,
		},
	})
	if err != nil {
		return nil, err
	}
	return &ExtractedMemory{
		ID:         cr.Memory.ID,
		Content:    cr.Memory.Content,
		Durability: cr.Memory.Metadata.Durability,
	}, nil
}

func (s *Service) isSemanticDuplicate(ctx context.Context, projectID, safeContent string, anchors []store.OriginAnchor, candidates []store.ScoredMemory) bool {
	lines := make([]string, len(candidates))
	for i, m := range candidates {
		tag := "[permanent]"
		if m.Metadata.Durability == "temporary" {
			tag = "[temporary]"
		}
		lines[i] = strconv.Itoa(i+1) + ". " + tag + " " + projectScopeTag(m.ProjectID) + " " + m.Content + " " + FormatTemporalContext(m.CreatedAt, m.Metadata.OriginAnchors)
	}
	selfTC := FormatTemporalContext(FormatISO(time.Now()), anchors)
	prompt := MemoryTimeRules +
		"\n\nNew memory to add (" + projectScopeTag(projectID) + "): \"" + safeContent + "\" " + selfTC +
		"\n\nExisting memories in the database:\n" + strings.Join(lines, "\n") +
		dedupTailPrompt

	resp, derr := s.LLM.Complete(ctx, llm.Request{Prompt: prompt})
	if derr != nil {
		log.Printf("[Memory] Dedup LLM call failed, proceeding with add: %v", derr)
		return false
	}
	return isDuplicateVerdict(resp.Text)
}

func (s *Service) runTemporaryCleanup(ctx context.Context, req ExtractRequest, conversation string, loc *time.Location) ([]ExtractedMemory, error) {
	noAccess := false
	noRewrite := false
	var userIDs []string
	if req.UserID != "" {
		userIDs = []string{req.UserID}
	}
	sr, err := s.Search(ctx, SearchRequest{
		Query:          conversation,
		Limit:          40,
		Threshold:      0.3,
		UserIDs:        userIDs,
		AgentID:        req.AgentID,
		ProjectID:      req.ProjectID,
		ProjectAliases: req.ProjectAliases,
		RecordAccess:   &noAccess,
		RewriteQuery:   &noRewrite,
	})
	if err != nil {
		return nil, err
	}
	scoped := filterProjectScope(sr.Results, req.ProjectID, req.ProjectAliases, 20)
	var tempMems []store.ScoredMemory
	byID := map[string]store.ScoredMemory{}
	for _, m := range scoped {
		if m.Metadata.Durability == "temporary" {
			tempMems = append(tempMems, m)
			byID[m.ID] = m
		}
	}
	if len(tempMems) == 0 {
		return nil, nil
	}

	lines := make([]string, len(tempMems))
	for i, m := range tempMems {
		created := m.CreatedAt
		if t, ok := ParseTimestamp(m.CreatedAt); ok {
			created = t.In(loc).Format("2006-01-02 15:04:05")
		}
		lines[i] = `- id: "` + m.ID + `", scope: "` + projectScopeTag(m.ProjectID) + `", created: "` + created + `", content: "` + m.Content + `"`
	}
	nowStr := time.Now().In(loc).Format("2006-01-02 15:04:05")
	prompt := "Current date and time: " + nowStr +
		"\n\nCurrent conversation context:\n" + conversation +
		"\n\nTemporary memories related to this conversation:\n" + strings.Join(lines, "\n")

	resp, err := s.LLM.Complete(ctx, llm.Request{
		System: temporaryMemoryCleanupPrompt,
		Prompt: prompt,
	})
	if err != nil {
		return nil, err
	}
	ids := parseStringArray(resp.Text)
	seen := map[string]bool{}
	var deleted []ExtractedMemory
	for _, id := range ids {
		hit, ok := byID[id]
		if !ok || seen[id] {
			continue
		}
		seen[id] = true
		if err := s.Delete(ctx, id); err != nil {
			continue
		}
		deleted = append(deleted, ExtractedMemory{ID: hit.ID, Content: hit.Content, Durability: "temporary"})
	}
	return deleted, nil
}

func joinUserText(msgs []TurnMessage) string {
	var parts []string
	for _, m := range msgs {
		if m.Role == "user" {
			parts = append(parts, m.Content)
		}
	}
	return strings.Join(parts, "\n")
}

func resolveLocation(tz string) *time.Location {
	if valid := ValidateTimeZone(tz); valid != "" {
		if loc, err := time.LoadLocation(valid); err == nil {
			return loc
		}
	}
	return time.Local
}
