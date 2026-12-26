# CLI, Configuration & Operations Reference

> **Audience**: Operators, CLI users, and AI-agent automation authors. **Prerequisites**: Built `tea-memory` binary on `PATH` (Go `1.26+` if building from source). **Outcomes**: Configure providers and models, operate all CLI subcommands, inspect on-disk state, and diagnose common failures. **visibility**: public

## Global Flags

Global flags may appear before or after any subcommand (stopped by `--`):

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir <path>` | `$TEA_MEMORY_HOME` or `~/.tea-memory` | Override the data directory |
| `--json[=true\|false]` | `false` | Emit machine-readable JSON to stdout (errors to stderr) |
| `--direct[=true\|false]` | `false` | Bypass the background daemon and open SQLite directly |

Command-specific flags must appear before positional arguments (standard Go `flag` parsing).

## CLI Command Reference

### Memory CRUD & Retrieval

| Command | Key Flags | Behavior |
|---------|-----------|----------|
| `add [flags] <content>` | `--project`, `--agent`, `--user`, `--thread`, `--durability` (`permanent`\|`temporary`), `--source` (`manual`\|`auto`\|`chat`), `--tag` (repeatable) | Redacts secrets, computes vector if an embedder is ready, and stores text even when embeddings fail |
| `search [flags] <query>` | `--limit` (`10`), `--threshold` (config default `0.1`), `--project`, `--only-project`, `--agent`, `--user`, `--tag` (repeatable), `--rewrite`, `--no-rewrite` | Vector search with project boost (`+0.05` same / `-0.15` other), falling back to CJK-aware IDF lexical ranking; human output displays project badges, tags, durability, date, and rewritten query on stderr |
| `retrieve [flags] <message>` | `--limit` (`maxRetrievedMemories`, default `5`), `--threshold` (`0.1`), `--project`, `--only-project`, `--agent`, `--user`, `--thread`, `--rewrite`, `--no-rewrite`, `--auto` | Runs search and formats hits into a turn-ready prompt context block with chronology and project labels |
| `list [flags]` | `--limit` (`20`), `--offset` (`0`), `--project`, `--agent`, `--user`, `--thread` | Lists memories newest first; human output includes source/durability, project, agent, tags, and date |
| `get <id>` | — | Fetches one memory by ID |
| `update <id> <new-content>` | — | Redacts and updates content; recomputes vector or drops stale vector if embedding fails |
| `delete <id>` | — | Permanently deletes one memory and its vector |
| `clear --yes [flags]` | `--yes` (required), `--project`, `--agent`, `--user`, `--thread` | Deletes matching memories; refuses to run without `--yes` |

### Extraction, Sleep Consolidation & Archive

| Command | Key Flags | Behavior |
|---------|-----------|----------|
| `extract [flags]` | `--file <path\|->`, `--user-msg` + `--assistant-msg`, `--project`, `--agent`, `--user`, `--thread`, `--message-id`, `--tz` (IANA zone), `--auto` | Runs after-turn LLM extraction, explicit forget deletion, two-stage deduplication, and temporary memory cleanup |
| `sleep status` | — | Shows active sleep state, latest run, next scheduled date, settings, and archive count |
| `sleep preview` | — | Dry-run across all 3 consolidation layers without mutating any table; human output lists concrete archive and synthesis proposals; `Ctrl-C` cancels cleanly |
| `sleep run` | — | Triggers an async manual 3-layer sleep cycle (`202 Accepted` over daemon) and polls progress until completion (`Ctrl-C` detaches without aborting the daemon run) |
| `sleep cancel` | — | Requests cancellation on a running daemon (requires running daemon; does not spawn one) |
| `sleep runs [flags]` | `--limit` (`20`) | Lists sleep consolidation audit history |
| `archive list` | — | Lists up to 50 soft-deleted memories from `memory_archive` |
| `archive restore <archive-id>` | — | Restores an archived memory, recomputes its vector when possible, and returns `mergedTarget` for `llm_merge` entries |

### Models, Config, Daemon & MCP

| Command | Key Flags | Behavior |
|---------|-----------|----------|
| `models list` | — | Lists the 3 curated offline models and download status |
| `models download <model-id>` | — | Downloads quantized ONNX + tokenizer files with read-stall timeout and atomic rename |
| `models delete <model-id>` | — | Deletes a cached local model (routes through a running daemon first to release mmap residency) |
| `rebuild` | — | Triggers an async embedding rebuild (`202 Accepted` over daemon) and polls progress until completion; aborts without wiping old vectors on any failure |
| `stats` | — | Returns total, vectorized, unvectorized, archive, source, agent, and project counts |
| `status` | — | Shows readiness, active vs stored embedding model, `needsRebuild`, and rebuild progress |
| `config show` | — | Prints sanitized configuration (`apiKey` fields stripped to `hasApiKey` booleans) |
| `config set <key> <value>` | — | Updates `config.json` via disk-only load (never persists transient env overrides) |
| `init [flags]` | `--model`, `--llm`, `--reuse-tea-auth`, `--skip-download`, `--yes` (`-y`) | Guided setup (interactive on TTY, flag-driven in scripts/CI) to choose local English vs multilingual embedding model, optionally download it, optionally configure `memory.llmModel` / opt-in `reuseTeaAuth`, and print `@futuretea/tea` + MCP snippets (never silently downloads, never creates empty DB, never implicitly reads `~/.tea/auth.json`) |
| `doctor` | — | Read-only end-to-end health check: daemon state (including stale `daemon.json`), storage/vector alignment (`needsRebuild`, unvectorized count), local model download status, and LLM config readiness with remediation hints (never spawns daemon, creates empty DB, probes paid remote endpoints, or prints secrets) |
| `daemon status\|stop\|restart` | — | Inspects daemon status, gracefully shuts down via authenticated `POST /api/shutdown` waiting for lock release, or cleanly restarts the daemon (`status`/`stop` never spawn a daemon) |
| `serve [flags]` | `--listen` (default `127.0.0.1:23101`) | Runs the loopback HTTP daemon and daily sleep scheduler in the foreground |
| `mcp [flags]` | `--transport` (`stdio`\|`http`), `--listen` (`127.0.0.1:23102`), `--token` | Starts the MCP JSON-RPC 2.0 server |
| `version` / `help` | — | Prints binary version or CLI usage |

Supported keys for `config set`: `listenAddr`, `reuseTeaAuth`, `memory.embeddingModel`, `memory.llmModel`, `memory.rewriteModel`, `memory.rewriteTimeoutMs` (`100..30000`), `memory.enabled`, `memory.autoRetrieve`, `memory.autoSummarize`, `memory.queryRewriting`, `memory.similarityThreshold` (`0..1`), and `memory.maxRetrievedMemories` (`1..20`). Edit `<dataDir>/config.json` directly for `memory.providers` and `memory.sleep` fields; a running daemon hot-reloads `config.json` on modification.

## Configuration (`config.json`)

Default location: `~/.tea-memory/config.json` (`0600`).

```json
{
  "listenAddr": "127.0.0.1:23101",
  "reuseTeaAuth": false,
  "memory": {
    "enabled": true,
    "autoRetrieve": true,
    "autoSummarize": true,
    "queryRewriting": false,
    "rewriteModel": "",
    "rewriteTimeoutMs": 3000,
    "maxRetrievedMemories": 5,
    "similarityThreshold": 0.1,
    "embeddingModel": "local:all-MiniLM-L6-v2",
    "llmModel": "",
    "providers": {},
    "sleep": {
      "enabled": true,
      "dailyTime": "03:00",
      "temporaryTtlDays": 30,
      "archiveRetentionDays": 30,
      "similarityMergeThreshold": 0.95,
      "llmMergeLow": 0.75,
      "llmEnabled": true,
      "llmBatchSize": 20,
      "dedupAcrossUserIds": true
    }
  }
}
```

### Provider Configuration Example

Set `memory.embeddingModel`, `memory.llmModel`, and/or `memory.rewriteModel` in `"provider:model"` format (for example `openai:gpt-4o-mini`, `anthropic:claude-haiku`, `google:gemini-2.5-flash`, or a custom key matching `memory.providers`). `memory.queryRewriting` defaults to `false` so recall runs directly against local vectors with zero remote LLM latency; when enabled, `memory.rewriteModel` (falling back to `memory.llmModel` when empty, or skipped when `"disabled"`/`"none"`) runs within `memory.rewriteTimeoutMs` (default `3000`, valid `100..30000`) without affecting extraction or sleep consolidation (which always use `memory.llmModel`). Set `memory.embeddingModel` to `"disabled"` or `"none"` to run in lexical-only mode.

```json
{
  "memory": {
    "embeddingModel": "local:multilingual-e5-small",
    "llmModel": "openai:gpt-4o-mini",
    "providers": {
      "openai": {
        "type": "openai",
        "apiKey": "<api-key>",
        "baseURL": "https://api.example.com/v1",
        "enabled": true
      },
      "ollama": {
        "type": "openai",
        "baseURL": "http://127.0.0.1:11434/v1",
        "enabled": true
      }
    }
  }
}
```

Provider resolution rules:

- Setting `"enabled": false` on a provider entry disables that provider for both LLM and embedding calls.
- Custom or local providers (such as `ollama` or a private proxy) never inherit built-in `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, or `~/.tea/auth.json` keys via wire-format `type`. Provide an explicit `apiKey` for remote custom endpoints; loopback URLs (`127.0.0.1`, `localhost`, `::1`) may omit `apiKey`.
- `~/.tea/auth.json` is never read unless `reuseTeaAuth` is `true` (or `TEA_MEMORY_REUSE_TEA_AUTH=1`). When enabled, reading is strictly read-only and scoped to exact provider IDs or official aliases (`claude` -> `anthropic`, `gemini` -> `google`).

## Environment Variables

| Variable | Scope | Effect |
|----------|-------|--------|
| `TEA_MEMORY_HOME` | CLI, daemon, `tea` extension | Overrides the data directory (default `~/.tea-memory`) |
| `TEA_MEMORY_DATA_DIR` | `tea` extension | Fallback data directory override when `TEA_MEMORY_HOME` is unset |
| `TEA_MEMORY_BIN` | `tea` extension | Overrides the `tea-memory` binary path used for lazy daemon respawn |
| `TEA_MEMORY_LISTEN` | CLI, daemon | Overrides `listenAddr` (must be loopback) |
| `TEA_MEMORY_REUSE_TEA_AUTH` | CLI, daemon | `1` or `true` enables opt-in read-only `~/.tea/auth.json` reuse |
| `TEA_MEMORY_EMBEDDING_MODEL` | CLI, daemon | Overrides `memory.embeddingModel` |
| `TEA_MEMORY_LLM_MODEL` | CLI, daemon | Overrides `memory.llmModel` |
| `TEA_MEMORY_REWRITE_MODEL` | CLI, daemon, `tea` extension | Overrides `memory.rewriteModel` |
| `TEA_MEMORY_REWRITE_TIMEOUT_MS` | CLI, daemon, `tea` extension | Overrides `memory.rewriteTimeoutMs` (`100..30000`) |
| `TEA_MEMORY_REWRITE_ALWAYS` | Daemon, `--direct` | `1` bypasses the 30-minute query rewrite circuit breaker |
| `TEA_MEMORY_MCP_TOKEN` | `mcp --transport http` | Explicit bearer token for HTTP MCP (otherwise generates `0600` `mcp.json`) |
| `TEA_HOME` | Credential lookup | Overrides `~/.tea` when `reuseTeaAuth` is enabled |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | Built-in `openai` provider | API key and optional base URL override |
| `ANTHROPIC_API_KEY` | Built-in `anthropic` / `claude` | API key for Anthropic completions |
| `GOOGLE_API_KEY`, `GEMINI_API_KEY` | Built-in `google` / `gemini` | API key sent via `x-goog-api-key` header |

## Curated Local Embedding Models

| Model ID | HuggingFace Repo | Dims | Size | Notes |
|----------|------------------|------|------|-------|
| `all-MiniLM-L6-v2` (default) | `Xenova/all-MiniLM-L6-v2` | 384 | ~23 MB | Lightweight English-first |
| `multilingual-e5-small` | `Xenova/multilingual-e5-small` | 384 | ~118 MB | 100+ languages including CJK |
| `paraphrase-multilingual-MiniLM-L12-v2` | `Xenova/paraphrase-multilingual-MiniLM-L12-v2` | 384 | ~118 MB | Multilingual semantic similarity |

## Data Directory Layout

All files under `<dataDir>` (`0700`) are created with `0600` permissions:

- `config.json`: persisted configuration (hot-reloaded by the daemon).
- `memory.db`, `memory.db-wal`, `memory.db-shm`: SQLite WAL database and companion files.
- `daemon.json`: active daemon `{pid, addr, token, version, startedAt}` written atomically on startup and removed on clean exit.
- `daemon.lock`: OS advisory `flock` file enforcing a single daemon and sleep scheduler instance per data directory.
- `daemon.log`: stdout/stderr log for lazily spawned background daemons.
- `mcp.json`: generated bearer token metadata when running `mcp --transport http` without `--token` or `TEA_MEMORY_MCP_TOKEN`.
- `.ext-notices.json`: once-ever setup notice markers (`recall:no-model`, `extract:no-llm`) written atomically (`0600`) by the `@futuretea/tea` extension when `dataDir` already exists, and cleared automatically on healthy recovery.
- `embedding-models/`: downloaded ONNX models and tokenizer JSON files.

## Troubleshooting

### Search returns `byWords: true` with `noEmbeddingModel: true`

- **Cause**: The default local model (`all-MiniLM-L6-v2`) has not been downloaded yet, or `memory.embeddingModel` is `"disabled"`.
- **Action**: Run `tea-memory models download multilingual-e5-small` (or `all-MiniLM-L6-v2`), then `tea-memory config set memory.embeddingModel local:multilingual-e5-small`. The next search triggers background vector backfill automatically, or run `tea-memory rebuild` immediately.

### Search warns about `vector dimension mismatch`

- **Cause**: The active embedding model produces a different vector dimension than previously stored vectors (or mixed dimensions exist).
- **Action**: Run `tea-memory rebuild` to recompute all vectors under the active model. Search remains functional via lexical fallback until rebuild completes.

### `status` reports `needsRebuild: true`

- **Cause**: `memory.embeddingModel` changed since stored vectors were computed.
- **Action**: Run `tea-memory rebuild`. If any embedding call fails mid-rebuild, existing vectors remain intact.

### `timed out waiting for tea-memory daemon to become ready`

- **Cause**: Another process holds the configured `listenAddr` port, or the daemon failed at startup.
- **Action**: Inspect `<dataDir>/daemon.log`, verify `listenAddr` in `config.json` (or `TEA_MEMORY_LISTEN`), or run `tea-memory serve` in the foreground to observe startup errors directly.

### Extraction or Layer 3 sleep synthesis is skipped

- **Cause**: `memory.llmModel` is empty, its provider is disabled, or credentials are missing.
- **Action**: Configure `memory.llmModel` (for example `tea-memory config set memory.llmModel openai:gpt-4o-mini`) and supply the matching API key via `config.json` or environment variable, then verify with `tea-memory config show`.

### Recovering a memory archived by sleep consolidation

1. Run `tea-memory archive list --json` to locate the `archive-id` (`id` field, not `originalId`).
2. Run `tea-memory archive restore <archive-id> --json`. For `llm_merge` entries, the response also includes `mergedTarget` pointing at the synthesized survivor memory so you can decide whether to keep or delete it.
