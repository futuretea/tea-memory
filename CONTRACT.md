# `tea-memory` Repository Contract

Normative system-level architecture boundaries, single-entry primitives, and security invariants for `github.com/futuretea/tea-memory`. Domain-engine invariants for retrieval, caching, extraction, rebuilds, and sleep consolidation live in [internal/memory/CONTRACT.md](./internal/memory/CONTRACT.md).

## Module Boundaries & Dependency Graph

```mermaid
flowchart TD
    CMD["cmd/tea-memory"] --> DAEMON["internal/daemon"]
    CMD --> MCP["internal/mcp"]
    CMD --> MEM["internal/memory"]
    CMD --> LLM["internal/llm"]
    CMD --> EMB["internal/embeddings"]
    CMD --> LCL["internal/localembed"]
    CMD --> STORE["internal/store"]
    CMD --> CFG["internal/config"]

    DAEMON --> MEM
    DAEMON --> EMB
    DAEMON --> LCL
    DAEMON --> CFG
    DAEMON --> STORE

    MCP --> MEM
    MCP --> STORE

    MEM --> STORE
    MEM --> EMB
    MEM --> LLM
    MEM --> CFG
    MEM --> REDACT["internal/redact"]

    EMB --> CFG
    EMB --> LCL
    EMB --> REDACT

    LLM --> CFG
    LLM --> REDACT

    LCL --> ERUN["internal/embedrun"]
    STORE --> REDACT
```

### Allowed Import Rules (Enforced via `tea-guard.yaml` & `go list`)

- **Leaf packages** (`internal/redact`, `internal/config`, `internal/embedrun`) MUST NOT import other internal packages.
- `internal/store` MAY import `internal/redact` only; it MUST NOT import `internal/memory`, `internal/embeddings`, `internal/llm`, or `internal/daemon`.
- `internal/localembed` MAY import `internal/embedrun` only.
- `internal/embeddings` MAY import `internal/config`, `internal/localembed`, and `internal/redact`.
- `internal/llm` MAY import `internal/config` and `internal/redact` only.
- `internal/memory` MAY import `internal/store`, `internal/embeddings`, `internal/llm`, `internal/config`, and `internal/redact` only (never `internal/localembed` directly; use `embeddings.ErrModelNotDownloaded`).
- `internal/daemon` MAY import `internal/memory`, `internal/localembed`, `internal/embeddings`, `internal/config`, and `internal/store` (DTO types and sentinel errors only); HTTP handlers MUST NOT open or query SQLite directly.
- `internal/mcp` MAY import `internal/memory` and `internal/store` only (zero daemon/config/SQLite coupling).
- Zero import cycles across all packages.

## Existing Primitives & Single Gates

| Primitive | Single Entry | Invariants Held | Forbidden Bypasses |
|-----------|--------------|-----------------|--------------------|
| Secret redaction | `redact.Text` (`internal/redact/redact.go`) | Redacts multi-line PEM blocks, provider keys, padded `Bearer` tokens, and `key=value` / JSON secrets before truncation, storage, or remote API calls. | Writing unredacted text to SQLite, truncating before redaction, or sending unredacted prompts/inputs to remote HTTP endpoints. |
| SQLite store & writes | `store.Open`, `(*store.DB).WriteTx` (`internal/store/store.go`) | Zero-CGO `modernc.org/sqlite` WAL, `busy_timeout(5000)`, `foreign_keys(ON)`, 5 canonical tables, `0700` dir / `0600` DB + `-wal`/`-shm`, every mutating write in `BEGIN IMMEDIATE`. SQLite triggers advance the reserved `memory_metadata.embedding_revision` key in the same transaction as each `memory_embeddings` insert, update or delete (absent means zero). | Direct `sql.Open` outside `internal/store`, mutating writes outside `WriteTx`, or linking CGO SQLite drivers. |
| Config & credential isolation | `config.Load`, `config.LoadFile`, `config.NewLive`, `config.Save`, `(*Config).ResolveTeaAuthKey` (`internal/config/config.go`) | Atomic `0600` save; `config set` and `init` mutate disk config via `LoadFile` so transient env vars never persist; `~/.tea/auth.json` is strictly read-only and opt-in (`reuseTeaAuth: true` or `TEA_MEMORY_REUSE_TEA_AUTH=1`); `init` never silently downloads models or enables `reuseTeaAuth` without explicit confirmation/flags; `SanitizedMap` strips all API keys. | Reading `~/.tea/auth.json` implicitly, persisting `Load()` output from `config set`/`init`, logging/returning raw `APIKey`, or accepting non-loopback `listenAddr`. |
| Loopback daemon & single-instance lock | `daemon.Listen`, `(*daemon.Server).Serve`, `daemon.AcquireLock`, `daemon.IsLockHeld`, `daemon.WaitLockReleased`, `daemon.EnsureRunning`, `daemon.RunningClient` (`internal/daemon/`) | Strictly loopback (`127.0.0.1` / `::1` / `localhost`); OS advisory `flock` (`daemon.lock`) prevents duplicate daemons/schedulers; fail-closed constant-time bearer auth from `0600` `daemon.json` (recording optional `version` alongside `GET /api/health` for upgrade detection); `POST /api/memories/rebuild` and `POST /api/memories/sleep/run` return `202 Accepted` (`409 Conflict` on mutual exclusion); authenticated `POST /api/shutdown` cancels `serveCtx` (`BaseContext` + scheduler + server) to drain active jobs cleanly before releasing `daemon.lock`; typed `*daemon.HTTPStatusError` for reconnect checks. | Binding `0.0.0.0` or non-loopback interfaces, serving protected routes (including `/api/shutdown`) without non-empty bearer token, spawning daemon from cancel/delete/stop/status/doctor helpers or active-job polls, or creating lock files during read-only probes. |
| Local ONNX embeddings | `(*localembed.Runner).Embed`, `Download`, `DeleteModel`, `Close` (`internal/localembed/`) | Curated 3-model catalog; `refuseSymlinks` across `cacheDir` and all descendant components; resettable read stall timeout + atomic temp rename; max 2 resident models (3m idle eviction) + 64-entry SHA-256 vector cache. | Following symlinks or relative paths under `cacheDir`, leaving partial downloads in place, or deleting resident model files without routing through a running daemon first. |
| Remote LLM & embedding clients | `(*llm.Client).Complete`, `(*embeddings.Client).Embed` (`internal/llm/`, `internal/embeddings/`) | Outbound text passes through `redact.Text`; Google API key sent in `x-goog-api-key` header (never query params); `ProviderConfig.Enabled == false` rejects provider; built-in env and `~/.tea/auth.json` keys resolve strictly for canonical provider IDs/aliases, never across custom providers by wire-format `type`. | Falling back by wire-format `kind` to `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`/`GOOGLE_API_KEY` or `~/.tea/auth.json` for custom/local providers, or putting keys in URLs. |
| Domain memory engine | `memory.Service` (`internal/memory/CONTRACT.md`) | Hybrid vector+CJK/code lexical retrieval and vector-free fallback, flat cache coherency, opt-in query rewrite (`memory.queryRewriting: false` default) with dedicated `memory.rewriteModel` (fallback `memory.llmModel`) + `memory.rewriteTimeoutMs` (`3000ms` default, `100..30000ms`) + 30m per-model circuit breaker, project-scoped extraction, lossless 3-layer sleep consolidation, and rebuild/sleep mutual exclusion. | Direct table mutations from callers or bypassing `Service` lifecycle (`Close`, `jobMu`, `bgMu`). |
| MCP adapter | `(*mcp.Server).ServeStdio`, `(*mcp.Server).HTTPHandler` (`internal/mcp/`) | Stdio frames bounded to 4 MiB with oversized-line draining and stdout reserved for JSON-RPC frames; `initialize` returns concise `instructions` guiding coding agents on recall/save hygiene; HTTP binds loopback only, fails closed on empty token, enforces `http`/`https` loopback `Origin`, stores generated token in `0600` `mcp.json` (never stderr); unified `daemonBackend` reconnects once on HTTP 401 or non-timeout transport error (never retrying timed-out requests or auto-respawning during active-job polls). | Logging to stdout in stdio mode, printing generated bearer tokens to stderr/logs, holding static unrecoverable daemon clients, or retrying timed-out non-idempotent POSTs. |
| `@futuretea/tea` extension & npm distribution | `registerTeaMemoryExtension` (`integrations/tea/tea-memory-ext.ts`), `resolveRecallTimeoutMs` (`integrations/tea/daemon-client.ts`), `resolveProjectScope` / `resolveProjectId` / `normalizeGitRemoteUrl` (`integrations/tea/project-id.ts`), `@futuretea/tea-memory` (`npm/tea-memory/`, `scripts/stage-npm-packages.mjs`) | Zero npm runtime deps; honors explicit `TeaMemoryExtensionOptions` (`binPath`, `dataDir`, `enabled`, `expectedVersion`, `autoRestartOnVersionMismatch`, `standbyWhenUninitialized`, `recallDedupTurns`, `recallTimeoutMs`) and `TEA_MEMORY_HOME` / `TEA_MEMORY_DATA_DIR` / `TEA_MEMORY_BIN`; coordinates per-turn `/api/memories/retrieve` HTTP timeout dynamically via `resolveRecallTimeoutMs` (`2500ms` base when query rewriting is off or has no active rewrite model, `max(2500, rewriteTimeoutMs + 2000)` when `memory.queryRewriting: true` with an active rewrite model, refusing symlinked/oversized `config.json`) so rewrite timeouts always leave headroom for fallback vector recall; supports silent read-only standby when `dataDir` has no `config.json`/`memory.db`/`daemon.json` (default `true` in `@futuretea/tea-memory`, `false` on standalone raw extension), activating immediately on `tea-memory init` or `/memory add`; forwards user and assistant text from `agent_end` without tool-call narration or tool results, leaving the extraction window to `Service.Extract` (see `internal/memory/CONTRACT.md`); only for requests over 4 MiB, sends the latest complete exchange if available without clipping its text; supports session-scoped `/memory pause` and `/memory resume` (disabling new recalls/extraction while preserving pinned turns, surviving in-session `session_tree` branch navigation and resetting only on `session_start`/`session_shutdown`); normalizes non-local Git `[remote "origin"]` URLs into credential-free lowercase `host/owner/repo` project IDs (stripping userinfo, query/fragment, and default ports while preserving explicit non-default ports; rejecting local paths/`file://` remotes) while consolidating linked git worktrees (`.git` `gitdir:` + `commondir`) to the main repository config, keeping submodules isolated on their own gitdir config, falling back to directory basename when no non-local `origin` exists, and passing legacy directory basename as `projectAliases` on search/retrieve/extract; pins each active user turn's recalled context (alongside recalled `memoryIds`) in place immediately after its originating user message via `pi.on("context")` as non-persisted `display: false` messages (keeping multi-turn and intra-turn tool-call prompt cache prefixes byte-identical, never retroactively pinning answered turns on image-only follow-ups, clearing stale pins on empty re-queries, excluding memory IDs whose pinned blocks remain live in `filtered` within the preceding `recallDedupTurns` user turns [default `5`, `0` disables] via stateless `excludeIds`, and never mutating `systemPrompt` in `before_agent_start`) and exposes previous-turn recall transparency via `/memory last`; stays silent on healthy turns, persists once-ever setup notices (`recall:no-model`, `extract:no-llm`) in `0600` atomic `<dataDir>/.ext-notices.json` (refusing non-regular/symlinked target files, auto-clearing on healthy recovery, never creating `dataDir`), and emits deduplicated once-per-session warning notices on runtime degradation (daemon unavailable, recall fallback/dim mismatch, extraction HTTP 5xx, failed version-upgrade restart); smoothly restarts an older running daemon at most once per session (semver `<`, never downgrading a newer or `-dev` daemon); `execFile`/`spawn` without `shell: true` (CLI shim relays `SIGINT`/`SIGTERM`/`SIGHUP` to child); recovers once from stale `daemon.json`/401; supports IPv6 `[::1]`; strips C0/C1/bidi control chars; npm aggregate package resolves 4 Unix platform `optionalDependencies` (`darwin-arm64`, `darwin-x64`, `linux-x64`, `linux-arm64`) and preserves MIT attribution (`LICENSE`, `THIRD_PARTY_NOTICES.md`). | Mutating `systemPrompt` in `before_agent_start`, shifting historical recall messages across turns and invalidating prompt cache prefixes, leaking embedded remote URL credentials/tokens or local paths into `projectId`, spawning a daemon during uninitialized standby or read-only `/memory` inspection, creating `dataDir` or following symlinks when writing `.ext-notices.json`, using `shell: true`, passing raw bracketed `[::1]` to `http.request({hostname})`, downgrading a newer daemon on version check, shipping unstripped `.ts` inside `node_modules/`, spamming per-turn notifications, or failing user turns when daemon is offline. |

## Cross-Cutting Invariants

1. **Zero-CGO single binary**: `go build ./cmd/tea-memory` MUST succeed without CGO or native shared libraries.
2. **Never lose memory text**: Missing, undownloaded, failing, or dimension-mismatched embedders MUST still persist `memories` rows and fall back to lexical search with explicit warning/notice flags.
3. **Attribution**: `internal/embedrun` is adapted from `yetone/alma` (MIT); keep attribution intact in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) and [LICENSE](./LICENSE).
