# Agent Integrations (`@futuretea/tea` & MCP Clients)

> **Audience**: `@futuretea/tea` users and MCP client integrators (Claude Code, Codex, AGY, Cursor). **Prerequisites**: Built `tea-memory` binary on `PATH` (Node.js `22.18+` for running extension tests). **Outcomes**: Mount the zero-dependency `tea` extension or connect any MCP client to `tea-memory`. **visibility**: public

## 1. `@futuretea/tea` Extension

`tea-memory-ext.ts` uses Node.js built-ins only (zero npm dependencies) and connects directly to the loopback `tea-memory` daemon:

- **Per-turn auto-recall**: hooks `pi.on("context")` to query `POST /api/memories/retrieve` (`auto: true`, `agentId: "tea"`, 2.5s timeout) and appends a non-persisted trailing context message (`customType: "tea-memory-recall"`, `display: false`). Never mutates `systemPrompt` in `before_agent_start`, keeping prompt-cache prefixes intact and complying with `no-before-agent-start-system-prompt`.
- **After-turn extraction**: hooks `pi.on("agent_end")` to send the last 4 text turns to `POST /api/memories/extract` (`auto: true`, local IANA timezone) in the background without blocking or failing turns.
- **Quiet by default, visible on degradation**: normal healthy recalls and extractions stay silent; when a key capability degrades (missing LLM skipping extraction, semantic recall fallback/dimension mismatch, daemon unavailable, or extraction HTTP 5xx error), the extension emits at most one warning notification per session pointing to `tea-memory init` or `tea-memory doctor` (reset on `session_start` / `session_tree` / `session_shutdown`).
- **`/memory` TUI command**: provides `/memory search <query>`, `/memory add <content>`, `/memory list [limit]`, `/memory last` (inspects memories silently recalled on the previous turn with scores and IDs), `/memory status`, `/memory sleep [status|preview|run]`, and `/memory doctor`.
- **Worktree-aware project scoping**: resolves linked git worktrees (`.git` `gitdir:` + `commondir`) back to the main repository name so memories stay shared across parallel worktrees, while regular repositories and submodules keep their own project IDs.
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
