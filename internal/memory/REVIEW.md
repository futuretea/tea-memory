# `internal/memory` Review Pitfalls

Extends root [REVIEW.md](../../REVIEW.md). Read [internal/memory/CONTRACT.md](./CONTRACT.md) before changing cache, search, extraction, rebuild, or sleep code.

## Hard-Won Pitfalls

| File | Pitfall | Required Pattern |
|------|---------|------------------|
| `cache.go` | Closing persistent `c.conn` before `COMMIT`/`ROLLBACK` returned a driver connection with an open transaction to `*sql.DB`, causing `cannot start a transaction within a transaction` in later `WriteTx` calls. | Use `tx, err := conn.BeginTx(ctx, nil)` with a single `defer` (registered before `defer rows.Close()`) that commits/rolls back on the open `conn` first, then drops `c.conn` on failure. |
| `cache.go` | Holding persistent `c.conn` deadlocked `:memory:` stores (`MaxOpenConnections == 1`). | Check `db.Stats().MaxOpenConnections == 1` and borrow/release the sole connection per call. |
| `cache.go` | Checking `len(snap.ids) == 0` before `snap.mixedDims` silently returned empty hits instead of triggering dim-mismatch lexical fallback. | Check `snap.mixedDims` before `len(snap.ids) == 0`. |
| `service.go`, `words.go`, `rebuild.go` | Checking `closed atomic.Bool` without a mutex raced `bgWG.Add(1)` against `Close()`'s `bgWG.Wait()`. | Register every background task via `startBg()` under `bgMu`; run shutdown once via `closeOnce`. |
| `extract.go`, `extract_parse.go` | Internal searches omitted `ProjectID` (allowing `repo-b` turns to hard-delete or false-dedup `repo-a` memories); raw-prose fallback stored LLM refusal text as permanent memories; greedy regex matched `[1]` prose annotations. | Over-fetch with `ProjectID`, apply `filterProjectScope`, pass `RecordAccess: false` + `RewriteQuery: false`, parse only balanced JSON spans (fenced blocks preferred), and return `nil` on plain prose. |
| `sleep.go`, `rebuild.go` | `context.AfterFunc` calling global `CancelSleep()` could abort a later run; `RebuildEmbeddings` did not block on active sleep; busy `RunSleepCycle` returned yesterday's completed row; `atomic.Value` storing mixed concrete error types across concurrent rebuild workers panicked at runtime. | Use per-run `*sleepToken`/`*rebuildJob`; acquire `jobMu` before `rebuild.mu`/`sleep.mu` in both paths; return existing run only when `activeRunID != ""` and DB status is `"running"`; capture first concurrent rebuild error via `sync.Once` + `error` (never `atomic.Value`). |
| `sleep_layers.go`, `sleep_similarity.go`, `sleep_helpers.go` | Dry-run preview double-proposed Layer 1 IDs in Layer 1 Expired and Layer 2/3; Layer 3 subset synthesis inherited unrelated kept members' `OriginAnchors`/tags; `parseMergeResponse` stopped on unrelated JSON objects. | Filter `rc.dryArchived` across all preview layers; compute synthesis metadata/representative from `sources := toArchive`; require `"delete"` or `"synthesize"` key; roll back partial syntheses if any create fails. |
