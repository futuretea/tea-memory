# Security Policy

## Trust Boundaries & Built-In Safeguards

`tea-memory` is designed as a **local-first, single-user** memory service with defense in depth:

- **Loopback-only network surfaces**: both the HTTP daemon (`127.0.0.1` / `::1` / `localhost`) and HTTP MCP server reject non-loopback listen addresses, fail closed without a per-launch `0600` bearer token, and enforce loopback `http`/`https` `Origin` checks on HTTP MCP.
- **Filesystem isolation**: `<dataDir>` defaults to `0700`; `config.json`, `memory.db`, `-wal`/`-shm`, `daemon.json`, `daemon.lock`, `daemon.log`, and `mcp.json` are written with `0600` permissions; local model downloads and deletions refuse symlinks across the entire cache path.
- **Redaction before persistence and egress**: `redact.Text` strips PEM private key blocks, common API keys, padded `Bearer` tokens, and `key=value` / JSON secrets before SQLite storage and before remote LLM or embedding requests.
- **Credential isolation**: `~/.tea/auth.json` is never read unless explicitly enabled (`reuseTeaAuth: true` or `TEA_MEMORY_REUSE_TEA_AUTH=1`), and custom/local providers never inherit built-in provider environment keys or `~/.tea/auth.json` keys by wire format.
- **No shell execution**: the `@futuretea/tea` extension and `@futuretea/tea-memory` CLI shim spawn binaries via `execFile` / `spawn` with explicit argument arrays (`shell: false`).

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report them privately using GitHub Security Advisories:

- <https://github.com/futuretea/tea-memory/security/advisories/new>

Include a clear description of the issue, reproduction steps or proof-of-concept, affected version/commit, and potential impact. We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Out of Scope

- Threats requiring an already-compromised local user account with direct read/write access to `~/.tea-memory/` or the user's running processes.
- Issues inside third-party LLM or embedding providers configured by the user.
