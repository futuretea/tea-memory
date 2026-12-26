# tea-memory

[![CI](https://github.com/futuretea/tea-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/futuretea/tea-memory/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

Local semantic memory service in pure Go (zero CGO). A single binary provides an AI-agent CLI, a loopback HTTP daemon (`127.0.0.1` / `::1`), an MCP JSON-RPC 2.0 server (`stdio` and loopback HTTP), and a zero-dependency `@futuretea/tea` extension so multiple coding agents (`tea`, Claude Code, Codex, AGY, Cursor) share one local memory store.

## Capabilities

- **Zero-CGO SQLite WAL store**: 5 canonical tables (`memories`, `memory_embeddings`, `memory_metadata`, `memory_archive`, `memory_sleep_runs`) with `BEGIN IMMEDIATE` atomic writes.
- **Offline pure-Go embeddings**: adapts Alma's MIT-licensed pure-Go and amd64/arm64 assembly quantized ONNX runtime (`internal/embedrun`) with 3 curated local models, plus optional OpenAI, Google, or custom OpenAI-compatible endpoints.
- **Vector-free lexical fallback**: persists memory text even without an embedder, falls back to CJK-aware IDF lexical ranking when embeddings are absent or mismatched, and backfills vectors once a provider is ready.
- **Turn-time recall & extraction**: direct local vector/hybrid recall by default (`memory.queryRewriting: false`), optional dedicated `memory.rewriteModel` + configurable `memory.rewriteTimeoutMs` (`3s` default) with a 30-minute per-model circuit breaker, formatted prompt context with `originAnchors` chronology and project labels, two-stage LLM deduplication, temporary memory cleanup, and CJK language locking.
- **Daily three-layer sleep consolidation**: exact NFC/whitespace deduplication and temporary TTL expiry, 4-block Cauchy-Schwarz similarity clustering, lossless LLM synthesis, dry-run preview, and reversible `memory_archive` restore.
- **Security by default**: secret and PEM redaction before storage and remote API calls, loopback-only HTTP with per-launch `0600` bearer tokens, `0700`/`0600` data directory permissions, and strictly opt-in `~/.tea/auth.json` reuse (`reuseTeaAuth: false`).

## Installation

### Via Homebrew (macOS and Linux)

```bash
brew install futuretea/tap/tea-memory
tea-memory --version
```

### Via npm (macOS `arm64`/`x64`, Linux `x64`/`arm64`)

```bash
# Install the prebuilt zero-CGO CLI globally
npm install -g @futuretea/tea-memory
```

`@futuretea/tea-memory` also exports the pre-compiled `@futuretea/tea` extension and resolves the platform binary automatically from `optionalDependencies` (see [integrations/tea/README.md](./integrations/tea/README.md)).

### Via GitHub Releases or Go Source

- Download a prebuilt archive (`darwin-arm64`, `darwin-x64`, `linux-x64`, `linux-arm64`) with `SHA256SUMS.txt` from [GitHub Releases](https://github.com/futuretea/tea-memory/releases).
- Or build from source with Go `1.26+` (no C compiler needed):

```bash
go install github.com/futuretea/tea-memory/cmd/tea-memory@latest
```

### AI Agent Skill

This repository ships a standalone Agent Skill at [skills/tea-memory/SKILL.md](./skills/tea-memory/SKILL.md) so AI coding agents (Claude Code, Codex, AGY, Cursor) apply consistent recall/save hygiene, worktree project scoping, safe `init`/`doctor`/`rebuild`/`sleep` workflows, and credential guardrails:

```bash
npx skills add futuretea/tea-memory --skill tea-memory -g
```

## Quick Start

```bash
# Guided first-time setup (choose local English vs CJK multilingual model, optional LLM, agent snippets)
tea-memory init
# Or non-interactively:
tea-memory init --model multilingual-e5-small --llm openai:gpt-4o-mini

# Inspect environment, daemon, models, vectors, and LLM readiness
tea-memory doctor
tea-memory daemon status
tea-memory daemon restart
tea-memory models list

# Download a local offline multilingual model (optional; works without vectors via lexical fallback)
tea-memory models download multilingual-e5-small

# Add, search, and format turn context (lazily starts the loopback daemon on 127.0.0.1:23101)
tea-memory add --project demo-project "Prefer zero-CGO Go CLIs"
tea-memory search --project demo-project "Go CLI preferences" --json
tea-memory retrieve --project demo-project "How should I build this CLI?" --json

# Run after-turn extraction (requires memory.llmModel) and dry-run sleep consolidation
tea-memory extract --project demo-project --user-msg "I prefer Go" --assistant-msg "Noted" --json
tea-memory sleep preview --json
tea-memory sleep run --json

# Serve MCP over stdio (default) or authenticated loopback HTTP
tea-memory mcp
tea-memory mcp --transport http --listen 127.0.0.1:23102

# Bypass the background daemon and operate directly against SQLite
tea-memory --direct list --json
```

## Build & Verify

Prerequisites: Go `1.26+` (no C compiler needed). Node.js `22.18+` is required only for the `@futuretea/tea` extension and npm packaging tests.

```bash
# Run standard verification suite (go vet, Go -race tests, extension & npm package tests)
make test

# Build zero-CGO binary locally and run offline lexical retrieval evaluation
make build
make eval

# Full maintainer gate (adds optional tea-guard and gitleaks checks when installed)
make ci
```

## Documentation

| Audience | Document | Purpose |
|----------|----------|---------|
| Operators & CLI users | [docs/cli-and-config.md](./docs/cli-and-config.md) | Complete CLI reference, `config.json` defaults, environment variables, local models, and troubleshooting |
| Integrators & platform engineers | [docs/api-and-mcp.md](./docs/api-and-mcp.md) | Loopback HTTP API routes, bearer auth discovery, and MCP JSON-RPC 2.0 tools |
| `@futuretea/tea` & MCP users | [integrations/tea/README.md](./integrations/tea/README.md) & [skills/tea-memory/SKILL.md](./skills/tea-memory/SKILL.md) | Embedded `@futuretea/tea-memory` npm package, symlink install, `/memory` TUI command, MCP snippets, and standalone Agent Skill |
| Developers & contributors | [docs/architecture.md](./docs/architecture.md) & [CONTRIBUTING.md](./CONTRIBUTING.md) | Architecture overview, development workflow, and PR checklist |
| Reviewers & maintainers | [CONTRACT.md](./CONTRACT.md), [REVIEW.md](./REVIEW.md) & [SECURITY.md](./SECURITY.md) | Normative module DAG, single-entry safety primitives, review standard, and vulnerability reporting |

## License

MIT — see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
