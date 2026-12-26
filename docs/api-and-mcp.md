# Loopback HTTP API & MCP Protocol Reference

> **Audience**: Platform engineers, agent harness developers, and tool integrators. **Prerequisites**: Familiarity with HTTP/JSON or MCP JSON-RPC 2.0. **Outcomes**: Authenticate against the loopback daemon, invoke all HTTP endpoints, and integrate `tea-memory` over stdio or HTTP MCP. **visibility**: public

## Loopback HTTP Daemon

### Discovery & Authentication

The daemon binds exclusively to loopback addresses (`127.0.0.1`, `::1`, or `localhost`; default `127.0.0.1:23101`) and writes runtime metadata atomically to `<dataDir>/daemon.json` (`0600`):

```json
{
  "pid": 12345,
  "addr": "127.0.0.1:23101",
  "token": "<per-launch-hex-token>",
  "version": "0.1.0",
  "startedAt": "2026-06-01T12:00:00Z"
}
```

- Every endpoint except `GET /api/health` requires the per-launch bearer token in either `X-Tea-Memory-Token: <token>` or `Authorization: Bearer <token>`.
- Requests exceeding 4 MiB are rejected.
- Long-lived clients should refresh `<dataDir>/daemon.json` (or invoke `tea-memory status --json` to lazily respawn the daemon) and retry once on connection errors or HTTP `401`, because daemon restarts rotate the per-launch token.

### HTTP Endpoints

#### Health, Config & Diagnostics

| Method & Path | Query / Body | Response |
|---------------|--------------|----------|
| `GET /api/health` | — (no auth) | `200` `{"ok": true, "pid": <int>, "version"?: "<semver>"}` |
| `POST /api/shutdown` | — (bearer auth) | `202` `{"success": true, "pid": <int>}` — triggers graceful shutdown, cancelling in-flight read-only requests and draining active jobs before removing `daemon.json` and releasing `daemon.lock` |
| `GET /api/config` | — | `200` sanitized config map (all `apiKey` values stripped to `hasApiKey`) |
| `GET /api/memories/status` | — | `200` `{ready, rebuilding, storedEmbeddingModel, activeEmbeddingModel, needsRebuild, rebuild, extractHealth?}` |
| `GET /api/memories/stats` | — | `200` `{total, withVectors, withoutVectors, archiveTotal, bySource, byAgent, byProject}` |

#### Memory CRUD

| Method & Path | Query / Body | Response |
|---------------|--------------|----------|
| `GET /api/memories` | `?limit=100&offset=0&projectId=&agentId=&userId=&threadId=` (`limit` capped at `500`) | `200` `{items, total, limit, offset}` |
| `POST /api/memories` | `{content, metadata?, projectId?, agentId?, userId?, threadId?, messageId?}` | `201` `{memory, vectorStored, warning?}` |
| `GET /api/memories/{id}` | — | `200` `Memory` or `404` |
| `PUT /api/memories/{id}` | `{content?, metadata?}` | `200` updated `Memory` or `404` |
| `DELETE /api/memories/{id}` | — | `204` or `404` |
| `DELETE /api/memories` | `?projectId=&agentId=&userId=&threadId=` | `200` `{"deleted": <int>}` |

#### Search, Turn Retrieval & After-Turn Extraction

| Method & Path | Request Body | Response |
|---------------|--------------|----------|
| `POST /api/memories/search` | `{query, limit?, threshold?, projectId?, projectAliases?, onlyProject?, agentId?, userIds?, threadId?, tags?, excludeIds?, recordAccess?, rewriteQuery?}` | `200` `{results, originalQuery, rewrittenQuery?, byWords, noEmbeddingModel?, warning?}` |
| `POST /api/memories/retrieve` | `{message, limit?, threshold?, projectId?, projectAliases?, onlyProject?, agentId?, userIds?, threadId?, excludeIds?, rewriteQuery?, auto?}` | `200` `{context, usedMemories, originalQuery, rewrittenQuery?, byWords, noEmbeddingModel?, warning?, skipped?}` |
| `POST /api/memories/extract` | `{messages: [{role, id?, content, sentAt?, timeZone?, summary?}], projectId?, projectAliases?, agentId?, userId?, threadId?, messageId?, timeZone?, auto?}` | `200` `{created, deleted, usedModel?, language?, skipped?}` |

Example `POST /api/memories/retrieve` request:

```bash
curl -sS -X POST "http://127.0.0.1:23101/api/memories/retrieve" \
  -H "X-Tea-Memory-Token: <token>" \
  -H "Content-Type: application/json" \
  -d '{"message":"How should I structure this Go CLI?","projectId":"demo-project","agentId":"tea","auto":true}'
```

#### Embeddings, Local Models, Sleep & Archive

| Method & Path | Query / Body | Response |
|---------------|--------------|----------|
| `POST /api/memories/rebuild` | — | `202` `{"success": true, "jobId": "<id>", "status": "rebuilding", "rebuild": RebuildProgress}` (`409` if rebuild/sleep active, `400` if no provider) |
| `GET /api/memories/rebuild-progress` | — | `200` `{jobId?, status, total, current, error?}` |
| `POST /api/memories/cancel-rebuild` | — | `200` `{"success": true, "message": "..."}` |
| `GET /api/memories/archive` | `?runId=&limit=50&offset=0` | `200` `{items, total}` |
| `POST /api/memories/archive/{id}/restore` | — | `200` `{memory, mergedTarget?, vectorStored, warning?}` or `404` |
| `GET /api/memories/sleep/status` | — | `200` `{sleeping, currentRunId?, lastRun?, nextRunDate, settings, archiveCount}` |
| `POST /api/memories/sleep/preview` | — | `200` `{"success": true, "report": {archiveProposed, synthesisProposed, examined, inputTokens, outputTokens, skipped?}}` (`409` if rebuild active; synchronous dry-run, client disconnect aborts) |
| `POST /api/memories/sleep/run` | — | `202` `{"success": true, "runId": "<id>", "status": "running", "run": SleepRun}` (`409` with optional `currentRunId` if sleep/rebuild active); poll `GET /api/memories/sleep/status` (fallback `GET /api/memories/sleep/runs`) |
| `POST /api/memories/sleep/cancel` | — | `200` `{"success": true}` |
| `GET /api/memories/sleep/runs` | `?limit=20` | `200` `{"runs": [...]}` |
| `GET /api/local-embeddings/models` | — | `200` `{"models": [...]}` |
| `GET /api/local-embeddings/progress` | — | `200` `{status, modelId?, file?, progress, loadedBytes?, totalBytes?, error?}` |
| `POST /api/local-embeddings/download` | `{"modelId": "multilingual-e5-small"}` | `202` `{"success": true, "message": "download started"}` |
| `DELETE /api/local-embeddings/models/{modelId}` | — | `200` `{"success": true}` |

Error responses use `{"error": "<message>"}` with standard HTTP status codes (`400`, `401`, `404`, `409`, `500`, `503`).

## MCP Server (JSON-RPC 2.0)

`tea-memory mcp` implements MCP protocol versions `2025-03-26` and `2024-11-05` with zero third-party MCP SDK dependencies. Its `initialize` response includes concise `instructions` guiding coding agents on when to call `memory_retrieve`, `memory_add`, and `memory_update`/`memory_delete`. By default it delegates to the local daemon (sharing one warm model cache and sleep scheduler, with automatic single-retry reconnection on daemon restart/token rotation). Pass `--direct` to open SQLite directly in-process.

### Transports

- **Stdio (`tea-memory mcp`, default)**: newline-delimited JSON-RPC 2.0 over stdin/stdout. Maximum frame size is 4 MiB; oversized frames return JSON-RPC `-32600` and drain cleanly without corrupting subsequent frames. Logs never write to stdout.
- **Loopback Streamable HTTP (`tea-memory mcp --transport http --listen 127.0.0.1:23102`)**:
  - Endpoint: `POST /mcp` (`Content-Type: application/json`; notifications without `id` return `202 Accepted`; requests return `200 OK`).
  - Rejects non-loopback listen addresses at startup.
  - Requires bearer token via `Authorization: Bearer <token>` or `X-Tea-Memory-Token: <token>`. When `--token` and `TEA_MEMORY_MCP_TOKEN` are omitted, writes generated token metadata to `<dataDir>/mcp.json` (`0600`) and cleans it up on shutdown.
  - Rejects any non-loopback or non-`http`/`https` `Origin` header with `403 Forbidden`.

### Exposed MCP Tools

| Tool | Required Args | Optional Args | Notes |
|------|---------------|---------------|-------|
| `memory_search` | `query` | `projectId`, `onlyProject`, `agentId`, `userId`, `limit`, `threshold`, `tags`, `rewriteQuery` | Semantic search with automatic CJK lexical fallback |
| `memory_retrieve` | `message` | `projectId`, `onlyProject`, `agentId`, `userId`, `limit`, `threshold`, `rewriteQuery` | Returns formatted prompt context block and `usedMemories` |
| `memory_add` | `content` | `projectId`, `agentId`, `userId`, `durability`, `tags`, `importance` | Persists with `source: "mcp"` after secret redaction |
| `memory_list` | — | `projectId`, `agentId`, `userId`, `limit` (`1..500`, default `20`), `offset` (`>= 0`) | Lists memories newest first |
| `memory_update` | `id`, `content` | — | Updates content and recomputes or drops vector |
| `memory_delete` | `id` | — | Deletes one memory by ID |
| `memory_status` | — | — | Returns combined `{status, stats, sleep}` snapshot |

Tool execution errors return MCP `{"isError": true, "content": [{"type": "text", "text": "<error>"}]}`. Unknown tools or malformed `tools/call` params return JSON-RPC `-32602`.

## Agent Harness Integrations

For `@futuretea/tea` extension setup and Claude Code / Codex / AGY MCP configuration examples, see [integrations/tea/README.md](../integrations/tea/README.md).
