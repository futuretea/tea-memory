# Agent Integrations (`@futuretea/tea` & MCP Clients)

> **Audience**: `@futuretea/tea` users and MCP client integrators (Claude Code, Codex, AGY, Cursor). **Prerequisites**: Built `tea-memory` binary on `PATH` (Node.js `22.18+` for running extension tests). **Outcomes**: Mount the zero-dependency `tea` extension or connect any MCP client to `tea-memory`. **visibility**: public

## 1. `@futuretea/tea` Extension

`tea-memory-ext.ts` uses Node.js built-ins only (zero npm dependencies) and connects directly to the loopback `tea-memory` daemon:

- **Per-turn auto-recall with in-place prompt-cache pinning, cross-turn dedup & coordinated timeout**: hooks `pi.on("context")` to query `POST /api/memories/retrieve` (`auto: true`, `agentId: "tea"`) and pins each turn's non-persisted recall block (`customType: "tea-memory-recall"`, `display: false`) immediately after its originating user message across both intra-turn tool-call loops and subsequent turns. Coordinates HTTP recall timeout dynamically via `resolveRecallTimeoutMs` (`2.5s` base when `memory.queryRewriting` is off or has no active rewrite model, `max(2500, rewriteTimeoutMs + 2000)` when enabled) so rewrite timeouts still leave headroom for fallback vector recall. Passes stateless `excludeIds` derived strictly from pinned blocks still alive in the active context within the preceding `recallDedupTurns` user turns (default `5`, set `0` to disable) so repeated topic turns avoid redundant re-injection while automatically re-enabling recall after compaction or window expiry. Never mutates `systemPrompt` in `before_agent_start`, keeping multi-turn prompt-cache prefixes byte-identical and complying with `no-before-agent-start-system-prompt`.
- **After-turn extraction**: on `agent_end`, the extension sends user and assistant text from the run to `POST /api/memories/extract` (`auto: true`, local IANA timezone) in the background. It omits tool results and tool-call messages, including progress text. The service selects the context for the model. If the request exceeds the 4 MiB HTTP limit, the extension sends just the latest complete user/assistant pair when available. It never clips either message; an oversized pair still triggers an error.
- **Silent standby when uninitialized**: when `standbyWhenUninitialized: true` (the default in `@futuretea/tea-memory`; `false` for standalone raw `tea-memory-ext.ts`), uninitialized data directories (no `config.json`, `memory.db`, or `daemon.json`) skip auto-recall and extraction with zero daemon spawns and zero warnings; read-only `/memory` commands report a standby hint until `tea-memory init` or `/memory add <fact>` activates it immediately without restarting.
- **Quiet by default, once-ever setup hints**: normal healthy recalls and extractions stay silent; setup hints (missing local embedding model or unconfigured LLM) are persisted once in `0600` `<dataDir>/.ext-notices.json` (auto-cleared when configured) so they never nag across new sessions, while runtime errors (daemon unavailable, dimension mismatch, extraction HTTP 5xx, failed version-upgrade restart) emit at most one warning per session.
- **`/memory` TUI command**: provides `/memory search <query>`, `/memory add <content>`, `/memory list [limit]`, `/memory last` (inspects memories silently recalled on the previous turn with scores and IDs), `/memory pause` / `/memory resume` (session-scoped incognito toggle that skips new recall and extraction while keeping already pinned turns intact), `/memory status`, `/memory sleep [status|preview|run]`, and `/memory doctor`.
- **Remote-normalized & worktree-aware project scoping**: parses `.git` and `[remote "origin"]` directly on disk (zero subprocesses) to normalize non-local Git remotes into credential-free lowercase `host/owner/repo` project IDs (stripping userinfo, query/fragment, and default ports while keeping explicit non-default ports), consolidating linked git worktrees (`.git` `gitdir:` + `commondir`) to the main repository config and keeping submodules isolated on their own gitdir config. Repositories without a non-local `origin` remote fall back to the directory basename; legacy directory-basename memories remain matched as `(this project)` via `projectAliases` across search, retrieve, and extraction.
- **Resilience**: honors `TEA_MEMORY_HOME` (and fallback `TEA_MEMORY_DATA_DIR`), supports IPv6 `[::1]` loopback addresses, and recovers once via `execFile` (no `shell: true`) if `daemon.json` is stale after a reboot or token rotation.

### Option A: Embed via `@futuretea/tea-memory` npm Package (Recommended for Built-in Integration)

`@futuretea/tea-memory` ships the pre-compiled ESM extension alongside platform-specific `optionalDependencies` (`@futuretea/tea-memory-darwin-arm64`, `@futuretea/tea-memory-darwin-x64`, `@futuretea/tea-memory-linux-x64`, `@futuretea/tea-memory-linux-arm64`):

```ts
import { registerTeaMemoryExtension } from "@futuretea/tea-memory";

// Automatically resolves the bundled platform binary and smoothly restarts
// older background daemons once per session when upgraded (never downgrades
// a newer daemon).
registerTeaMemoryExtension(pi);
```

Host overrides can be passed directly without mutating environment variables:

```ts
registerTeaMemoryExtension(pi, {
  dataDir: "/custom/tea-memory",
  binPath: "/custom/tea-memory-bin",
  enabled: true,
  autoRestartOnVersionMismatch: true,
  standbyWhenUninitialized: true, // default true in @futuretea/tea-memory
  recallDedupTurns: 5, // skip re-injecting IDs pinned within last 5 user turns (0 disables)
  // recallTimeoutMs: 5000, // optional explicit override; defaults to dynamic budget from config.json
});
```

### Option B: Manual Source Install (Symlink)

```bash
# Build or install the Go binary onto PATH
go install github.com/futuretea/tea-memory/cmd/tea-memory@latest

# Link the extension into ~/.tea/extensions/
mkdir -p ~/.tea/extensions
ln -sf /path/to/tea-memory/integrations/tea/tea-memory-ext.ts ~/.tea/extensions/tea-memory.ts
```

Optional environment variables for the extension:

- `TEA_MEMORY_HOME`: overrides the data directory where `daemon.json` is read (default `~/.tea-memory`).
- `TEA_MEMORY_BIN`: overrides the `tea-memory` binary path used for lazy daemon respawn and version-upgrade restarts (also takes precedence over the bundled platform binary).

### Verify Extension & npm Package Tests

```bash
node --test integrations/tea/tea-memory-ext.test.mjs npm/tea-memory/package.test.mjs
```

## 2. MCP Clients (Claude Code, Codex, AGY, Cursor)

### Stdio MCP (Recommended)

Stdio mode shares the single local daemon (one resident ONNX model cache and daily sleep scheduler) and automatically reconnects if the daemon restarts:

```json
{
  "mcpServers": {
    "tea-memory": {
      "command": "tea-memory",
      "args": ["mcp"]
    }
  }
}
```

### Loopback Streamable HTTP MCP

```bash
tea-memory mcp --transport http --listen 127.0.0.1:23102
```

When `--token` and `TEA_MEMORY_MCP_TOKEN` are omitted, `tea-memory` generates a per-launch bearer token stored in `<dataDir>/mcp.json` (`0600`) and rejects unauthenticated or non-loopback `Origin` requests. See [docs/api-and-mcp.md](../../docs/api-and-mcp.md) for the full tool schema.
