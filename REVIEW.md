# `tea-memory` Code Review Standard

> **Consumption protocol**: Before editing code, read `REVIEW.md` from the repository root down to the target package (closer files override parent files). Before design-sensitive changes or touching primitive/architectural boundaries, also read `CONTRACT.md` from the root down. During review, evaluate against all passes below and root/subpackage `CONTRACT.md`.

**Typical failure mode**: Silent memory loss, cross-project/cross-provider data or credential leakage, or breaking zero-CGO / vector-free degradation.

## Hard-Won Pitfalls

Real defects caught during implementation and review—check these first when touching the corresponding area:

| Area | Pitfall | Required Pattern |
|------|---------|------------------|
| `internal/llm`, `internal/embeddings` | Custom/local providers (`ollama`, third-party proxies) with empty `apiKey` leaked built-in env keys or `~/.tea/auth.json` keys via wire-format `kind`/`type` fallback, or rejected keyless loopback URLs. | Resolve env keys strictly by canonical provider ID (`openai`, `anthropic`/`claude`, `google`/`gemini`) and `~/.tea/auth.json` strictly for exact ID or official aliases; allow keyless loopback `baseURL`; never fall back by wire `type`. |
| `internal/llm`, `internal/embeddings` | `ProviderConfig.Enabled == false` was ignored or bypassed via fallback to env keys. | Check explicit map presence via `lookupProviderConfig`; reject disabled providers immediately without falling back to env keys. |
| `internal/config` | `config set` loaded config via `config.Load`, accidentally persisting transient process env overrides to `config.json`. | Always mutate disk config via `config.LoadFile` + `config.Save`. |
| `internal/daemon` | PID-file lock had TOCTOU race and could unlink another process's lock; generated HTTP tokens printed to stderr risked log exposure. | Use kernel advisory `syscall.Flock` (`daemon.lock`), write generated tokens only to `0600` metadata files (`daemon.json`/`mcp.json`), and fail closed on empty server token. |
| `internal/localembed` | Model download paths lacked full-path symlink checks and had unused read stall timeouts; `models delete` bypassed running daemon mmap cache. | Run `refuseSymlinks` across `cacheDir` and all descendant components; use resettable stall timer; route `models delete` through `daemon.RunningClient` when a daemon is active. |
| `cmd/tea-memory` | Long-lived `daemonMCPBackend` broke permanently after daemon restart/token rotation; `sleep cancel` spawned a daemon when none ran; `--json=false` fell through to subcommand args; `doctorStorage` silently reported `[ok] 0 memories` on corrupt SQLite or daemon errors; `init` triggered local model download when only `--llm` or `--reuse-tea-auth` was passed. | Reconnect once on `*daemon.HTTPStatusError` (401) or non-timeout transport error; use `daemon.RunningClient` for cancel/delete/stop/status helpers; parse boolean global flags via `strconv.ParseBool`; report `fail` on non-`os.ErrNotExist` stat/DB/HTTP errors in `doctor`; auto-download in `init` only when `--model` or `--yes` is explicitly supplied. |
| `integrations/tea` | Extension ignored `TEA_MEMORY_HOME`, stayed broken on stale `daemon.json` after reboot/rotation, and failed on IPv6 `[::1]` because Node `URL.hostname` keeps brackets. | Check `TEA_MEMORY_HOME` before `TEA_MEMORY_DATA_DIR`; retry once via CLI respawn on connection error/401; pass `URL` object directly to `http.request(u, ...)`. |

For `internal/memory` concurrency, SQLite pool, extraction, and sleep pitfalls, see [internal/memory/REVIEW.md](./internal/memory/REVIEW.md).

## Mandatory Review Passes

1. **Contract & DAG**: Verify `tea-guard check --format agent` (and `tea-guard test --format agent` when modifying rules) plus `go list -f '{{.ImportPath}}: {{.Imports}}' ./internal/... ./cmd/...` match [CONTRACT.md](./CONTRACT.md) (no `internal/memory -> internal/localembed`, no SQLite in `internal/daemon`, no cycles).
2. **Security, Redaction & Credentials**: Verify `redact.Text` runs before storage/truncation/outbound API calls; verify loopback-only binding, fail-closed constant-time bearer auth, and loopback `http`/`https` `Origin` check; verify `reuseTeaAuth` defaults to `false` and never leaks across custom providers; verify `refuseSymlinks` on local model paths; verify generated tokens never touch stdout/stderr/logs.
3. **Persistence & Concurrency**: Verify all writes use `WriteTx` (`BEGIN IMMEDIATE`); verify `embedCache` transaction lifecycle and `:memory:` compatibility; verify `bgMu` shutdown safety and `jobMu` rebuild-vs-sleep mutual exclusion.
4. **Degradation & Lossless Guarantees**: Verify zero-embedder / undownloaded-model / dim-mismatch create, search, retrieve, update, restore, extract, and sleep work without losing text; verify Layer 3 zero-wipe, subset provenance, and partial-synthesis rollback guards.
5. **Interop & Hygiene**: Verify MCP stdio 4 MiB framing & reconnect, `@futuretea/tea` extension `no-before-agent-start-system-prompt` & `shell: false`, zero personal paths/secrets (`gitleaks`), and MIT attribution in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Severity Calibration (Repo Deltas)

- **P0 (Blocker)**: Any memory data loss or silent drop, secret/credential leak (including cross-provider key leak or token printed to stderr/logs), non-loopback exposure or missing loopback auth, implicit `~/.tea/auth.json` read without opt-in, SQLite pool poisoning/corruption, or broken build/test.
- **P1 (Significant)**: Missing error propagation, goroutine/lock/FD leak, cross-project hard-delete or false dedup, unguarded rebuild/sleep race, dry-run mutation or double-proposal, dimension mismatch failing instead of lexical fallback, unrecoverable long-lived MCP/extension client on daemon restart, or `CONTRACT.md` boundary violation.
- **P2 (Improvement)**: File/function size over `400/60` lines (hard limit `600/80` for new files), input clamping/edge-case test gaps, or minor clarity improvements.

## Skip Paths

- `internal/embedrun/**`: Upstream MIT-licensed quantized ONNX runtime and test fixtures adapted from `yetone/alma`. Exempt from routine style/size review unless modified directly.
