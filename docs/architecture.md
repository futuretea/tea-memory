# Architecture & Design Overview

> **Audience**: Developers and contributors working on `tea-memory`. **Prerequisites**: Familiarity with Go and SQLite WAL basics. **Outcomes**: Understand how storage, embeddings, fallback retrieval, after-turn extraction, and three-layer sleep consolidation interact end to end. **visibility**: public

Normative import rules and single-entry safety gates live in [CONTRACT.md](../CONTRACT.md) and [internal/memory/CONTRACT.md](../internal/memory/CONTRACT.md). This document explains how those components fit together at runtime.

## Runtime Topology

```mermaid
flowchart LR
    CLI["CLI / Agent Client"] -->|"auto-spawn + HTTP (0600 bearer)"| DAEMON["Loopback Daemon (127.0.0.1)"]
    EXT["@futuretea/tea Extension"] -->|"context recall / agent_end extract"| DAEMON
    MCP["MCP Clients (stdio / HTTP)"] -->|"daemonBackend (reconnect)"| DAEMON
    DAEMON --> SVC["memory.Service"]
    DAEMON --> SCHED["Daily Sleep Scheduler"]
    SCHED --> SVC
    SVC --> CACHE["Flat float32 embedCache"]
    SVC --> STORE["SQLite WAL (modernc.org/sqlite)"]
    SVC --> EMB["embeddings.Client -> localembed / remote"]
    SVC --> LLM["llm.Client (OpenAI / Anthropic / Google)"]
```

A single locked daemon per data directory (`daemon.lock` via Unix `flock`) amortizes local ONNX model residency and ensures only one daily sleep scheduler runs at a time. Callers that need standalone operation can pass `--direct` to open SQLite directly in-process.

## Storage Model (`internal/store`)

`tea-memory` uses upstream zero-CGO `modernc.org/sqlite` in WAL mode (`busy_timeout(5000)`, `foreign_keys = ON`) with five tables:

- `memories`: primary facts, structured JSON metadata (`source`, `tags`, `importance`, `durability`, `expiresAt`, `accessCount`, `originAnchors`), and scope columns (`thread_id`, `message_id`, `user_id`, `agent_id`, `project_id`).
- `memory_embeddings`: `memory_id`, `dims`, little-endian IEEE-754 `float32` BLOB, and `updated_at`. Storing vectors in a separate standard BLOB table avoids native SQLite extensions and ensures text rows persist even when no embedder works.
- `memory_metadata`: key-value store tracking `embedding_model` and `embedding_revision`. On open, SQLite triggers are installed for inserts, updates and deletes on `memory_embeddings`. They advance the revision in the same transaction, including for writes from other processes. Existing databases start at revision zero without rewriting vectors.
- `memory_archive`: soft-deleted rows created by sleep consolidation with `archived_reason`, `archived_by` (run ID), and optional `merged_into` survivor ID for lossless recovery.
- `memory_sleep_runs`: audit log of manual and scheduled consolidation runs, archived counts per layer, token usage, and failure details.

Every mutating write runs inside `WriteTx` (`BEGIN IMMEDIATE`), serializing concurrent writers cleanly across the daemon and `--direct` CLI processes.

## Embeddings & In-Memory Vector Cache

### Local Pure-Go Inference (`internal/embedrun` + `internal/localembed`)

`internal/embedrun` runs `transformers.js`-compatible quantized int8 ONNX transformer models (`all-MiniLM-L6-v2`, `multilingual-e5-small`, `paraphrase-multilingual-MiniLM-L12-v2`) in pure Go with amd64/arm64 assembly kernels. `localembed.Runner` keeps at most 2 models resident in memory, evicts models idle for 3 minutes, caches the 64 most recent SHA-256 text vectors per model, and guards model downloads against path traversal, symlinks, and network stalls.

### Retrieval Caches (`internal/memory/cache.go`, `word_index.go`)

Lexical search reads IDs and text in stable order on each query. The first query scans directly; the next query over identical rows attempts to build an in-memory inverted index. Other queries scan while the index builds. If the build is cancelled, searches keep scanning until the corpus changes. A ready index skips document tokenization, even across access-count updates. A change to the text, IDs or row order starts a new scan. The cache targets 32 MiB per service (an estimate, not a heap limit); oversized corpora or indexes use the direct scan. Both paths share the same scoring and filtering.

Cosine search scans a flat `[]float32` snapshot and computes the query squared norm once. A dedicated read connection checks `PRAGMA data_version` and the local write generation before each scan. A database change (including a hit counter update) prompts a check of the vector revision, count, latest update and dimension range. Single-connection stores check these directly on a borrowed connection. If the vector watermark and local generation still match, the snapshot is reused. Otherwise the same read transaction decodes the BLOBs directly into a new snapshot, which is published after commit.

## Retrieval, Fallback & Query Rewriting

```mermaid
flowchart TD
    Q["Query"] --> E{"Embedder & vectors ready?"}
    E -- "No / undownloaded / dim mismatch" --> WORDS["CJK-aware IDF lexical search"]
    E -- "Yes (vecCnt > 0)" --> RW{"Rewrite enabled & breaker closed?"}
    RW -- "Yes" --> LLM["LLM rewrite (rewriteModel/llmModel, default 3s budget)"]
    LLM -- "In budget" --> VEC["Embed rewritten query & cosine scan"]
    LLM -- "Overrun / error" --> VEC0["Embed original query & cosine scan"]
    RW -- "No" --> VEC0
    VEC --> RANK["Project boost (+0.05 / -0.15) & hydrate"]
    VEC0 --> RANK
    WORDS --> RANK
```

- **Hybrid vector + CJK/code lexical ranking (`internal/memory/search.go`, `words.go`, `cache.go`)**: tokenizes non-CJK words plus camelCase/PascalCase/acronym identifier sub-tokens (weight `0.7` alongside full identifier `1.0`), CJK bigrams (`1.0`/`0.5`), and single non-stop characters (`0.3`). When vectors are ready, `Search` blends cosine similarity with a bounded lexical boost (`+0.15 * lex`, zero penalty to pure semantic matches, rescuing unvectorized pending rows and breaking near-identical vector ties on exact error codes/identifiers or cross-script CJK+English queries); without vectors, it falls back cleanly to pure IDF lexical ranking. Run the offline 35-query evaluation with `go test -v -run TestRetrievalEvalLexicalBaseline ./internal/memory` (and optionally `TEA_MEMORY_EVAL_MODELS_DIR=<dir> go test -v -run TestRetrievalEvalRealLocalModels ./cmd/tea-memory` against local ONNX models).
- **Background backfill (`FillVectors`)**: whenever `vecCnt < memCnt` and an embedder is ready, `Search` schedules a tracked background backfill (200 rows per pass, 10-minute cooldown after repeated failures) while pausing during rebuilds.
- **Opt-in query rewriting & circuit breaker (`internal/memory/rewrite.go`)**: disabled by default (`memory.queryRewriting: false`) so turn-time recall runs directly against local vectors with zero remote LLM latency/cost. When explicitly enabled (in `config.json` or per request via `--rewrite` / `rewriteQuery: true`), it uses dedicated `memory.rewriteModel` (falling back to `memory.llmModel` when empty) within `memory.rewriteTimeoutMs` (default `3000ms`, `100..30000ms`). Three consecutive budget overruns for a model open a 30-minute per-model rest window so slow models stop adding per-turn latency while extraction and sleep consolidation remain strictly bound to `memory.llmModel`.
- **Project isolation & formatting (`Retrieve`)**: same-project memories receive a `+0.05` rank boost and `(this project)` label; other-project memories receive a `-0.15` penalty and a warning telling the agent not to apply them to the current workspace.

## After-Turn Extraction & Chronology

`Service.Extract` requires at least two messages and selects the model input for both automatic and manual extraction. It uses the last four messages (or fewer). If that would drop the latest user request and there is a subsequent answer, it uses the request and final answer instead. Empty messages and summaries do not count as either side of that pair.

1. **Language locking (`internal/memory/language.go`)**: detects Chinese, Japanese, or Korean from user prose while excluding fenced code blocks and paths/URLs; falls back to the newest 40 stored memories when the current turn is inconclusive.
2. **Chronology anchors (`internal/memory/chronology.go`)**: attaches validated `{messageId, sentAt, timeZone}` `originAnchors` from non-summary user messages so saved-at timestamps are never confused with event or deadline dates.
3. **Explicit forget & two-stage dedup (`internal/memory/extract.go`)**: parses balanced JSON operations (rejecting plain-text refusals), confirms explicit delete operations against project-scoped candidates, and runs two-stage semantic + LLM deduplication before storing new memories. All internal extraction searches disable `recordAccess` and restrict candidates to global + current project scope.
4. **Temporary cleanup**: searches related temporary memories in scope and lets the LLM retire expired or superseded ones, strictly allowlisting returned IDs to the candidate temporary set.

## Three-Layer Sleep Consolidation

Triggered manually (`tea-memory sleep run`), previewed dry-run (`tea-memory sleep preview`), or run daily by the daemon scheduler (`RunSleepScheduler`, healing interrupted `running` rows on startup and backing off after 3 failures in one local day):

1. **Layer 1 (Rules)**: archives exact duplicates after Unicode NFC + whitespace normalization while preserving distinct `TemporalDuplicateIdentity` entries and agent/project boundaries, then archives temporary memories past `expiresAt` or older than `temporaryTtlDays` with zero accesses.
2. **Layer 2 (Similarity Clustering)**: computes pairwise similarities per user namespace via pre-normalized unit vectors and exact 4-block Cauchy-Schwarz suffix-norm pruning (zero false negatives), filters pairs to matching `agentId` and `projectId`, splits oversized clusters (`> 50`), and merges near-duplicates (`>= 0.95`) unless temporary/anchored entries require LLM temporal mediation.
3. **Layer 3 (Lossless LLM Synthesis)**: processes clusters in batches (`llmBatchSize`, default `20`), prompts with temporal context and cluster-first language locking, enforces zero-wipe and partial-synthesis rollback guards, attaches provenance (`OriginAnchors`, tags, representative) strictly from archived sources, and soft-archives subsumed originals with `merged_into` pointing at the survivor.
4. **Archive purge**: removes `memory_archive` entries older than `archiveRetentionDays` (default 30 days) on real runs.

## Trust & Security Boundaries

- **Redaction before storage and egress**: `redact.Text` strips PEM blocks, provider tokens, padded `Bearer` headers, and key-value/JSON secrets before SQLite persistence and before remote LLM or embedding requests.
- **Credential isolation**: `~/.tea/auth.json` is never touched unless `reuseTeaAuth` is explicitly enabled; custom providers never inherit built-in env or `~/.tea/auth.json` keys.
- **Local-only surfaces**: both the daemon HTTP API and HTTP MCP bind exclusively to loopback, require per-launch `0600` bearer tokens, and reject non-loopback `Origin` headers on HTTP MCP.
- **Mutual exclusion & clean shutdown**: `jobMu` prevents concurrent `RebuildEmbeddings` and sleep/preview jobs; `bgMu` + `closeOnce` drains all tracked background goroutines before closing SQLite on `SIGINT`/`SIGTERM`.
