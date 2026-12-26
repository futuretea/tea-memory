# Contributing to `tea-memory`

Thanks for your interest in contributing to `tea-memory`!

## Prerequisites

- **Go 1.26+** (zero CGO required; no C compiler needed)
- **Node.js 22.18+** (for `@futuretea/tea` extension and `@futuretea/tea-memory` npm package tests)

## Architecture & Review Contracts

Before editing code, read:

- [CONTRACT.md](./CONTRACT.md) — normative module dependency graph, single-entry safety primitives, and cross-cutting invariants.
- [REVIEW.md](./REVIEW.md) — hard-won pitfalls and mandatory review passes.
- [internal/memory/CONTRACT.md](./internal/memory/CONTRACT.md) & [internal/memory/REVIEW.md](./internal/memory/REVIEW.md) — domain invariants when touching retrieval, vector caching, extraction, rebuilds, or sleep consolidation.

If a change alters architectural boundaries, persistence schemas, or safety primitives, update the relevant `CONTRACT.md` in the same PR.

## Local Verification

```bash
# Standard verification (go vet, Go -race tests, extension & npm packaging tests)
make test

# Verify zero-CGO binary build without leaving artifacts
make build-check

# Run offline 35-query CJK/code retrieval evaluation
make eval

# Optional: verify 4-platform zero-CGO cross-build and npm staging into dist/npm
make npm-stage VERSION=0.1.0-dev
```

Maintainers with `tea-guard` and `gitleaks` installed can run the full local gate with `make ci`.

## Pull Request Checklist

- Zero CGO dependencies (`CGO_ENABLED=0 go build ./cmd/tea-memory` passes).
- Zero private hosts, personal filesystem paths, API keys, tokens, or secrets in tracked files, tests, docs, or logs.
- No modifications to MIT attribution in [LICENSE](./LICENSE) or [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
- Tests added or updated alongside behavioral changes.
