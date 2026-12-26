# Repository Instructions (`tea-memory`)

## Repo Contract

This repository uses normative `CONTRACT.md` and `REVIEW.md` contracts:

- Before editing code, read `REVIEW.md` from the repository root down to the target package (closer files override parent files; any referenced skill wiring is mandatory).
- Before design-sensitive changes or touching architectural/primitive boundaries, also read `CONTRACT.md` from the repository root down—verify existing primitives and single gates first, and do not bypass them.
- Any change that alters architectural boundaries, persistence schemas, or safety primitives MUST update the affected `CONTRACT.md` in the same change.
- During code review, read `REVIEW.md` from the repository root down (its review passes, pitfalls, and severity calibration are the repository's review standard), and check `CONTRACT.md` whenever boundaries or primitives are touched.

## Development & Verification

- Pure Go (`go 1.26+`), zero CGO required (`modernc.org/sqlite` + pure-Go `internal/embedrun`).
- Zero-dependency `@futuretea/tea` extension under `integrations/tea/` (Node.js 22.18+ built-ins only).
- Run `make ci` before finishing any change (executes all checks below with zero workspace artifacts), or run individually:
  - `go vet ./...`
  - `go test -race -count=1 ./...`
  - `CGO_ENABLED=0 go build ./cmd/tea-memory`
  - `node --test integrations/tea/tea-memory-ext.test.mjs` (when touching `integrations/tea/` or daemon HTTP DTOs)
  - `tea-guard check --all --format agent` & `tea-guard test --format agent` (when available)
  - `gitleaks detect --source . --no-git` (when available)
- Open-source hygiene: zero private hosts, personal filesystem paths, API keys, tokens, or secrets in tracked files, tests, docs, or logs.
