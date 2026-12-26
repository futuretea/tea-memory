.PHONY: ci vet build build-check test test-go test-ext guard secrets eval npm-stage help

.DEFAULT_GOAL := ci

help: ## Show available local CI targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

vet: ## Run go vet across all packages
	go vet ./...

build: ## Build zero-CGO tea-memory binary in repository root
	CGO_ENABLED=0 go build -o tea-memory ./cmd/tea-memory

build-check: ## Verify zero-CGO build without leaving artifacts in workspace
	@tmpbin=$$(mktemp) && trap 'rm -f "$$tmpbin"' EXIT && CGO_ENABLED=0 go build -o "$$tmpbin" ./cmd/tea-memory

test-go: ## Run Go unit and integration tests with race detector
	go test -race -count=1 ./...

test-ext: ## Run @futuretea/tea extension and npm package staging tests
	node --test integrations/tea/tea-memory-ext.test.mjs npm/tea-memory/package.test.mjs

test: vet test-go test-ext ## Run Go vet, Go race tests, and Node extension tests

guard: ## Run tea-guard full static contract check and rule fixture tests
	@command -v tea-guard >/dev/null 2>&1 || { echo "error: tea-guard not found on PATH" >&2; exit 1; }
	tea-guard check --all --format agent
	tea-guard test --format agent

secrets: ## Scan working tree for leaked secrets via gitleaks
	@command -v gitleaks >/dev/null 2>&1 || { echo "error: gitleaks not found on PATH" >&2; exit 1; }
	gitleaks detect --source . --no-git

eval: ## Run offline lexical retrieval eval (plus local ONNX eval when TEA_MEMORY_EVAL_MODELS_DIR is set)
	go test -v -count=1 -run TestRetrievalEvalLexicalBaseline ./internal/memory
	@if [ -n "$$TEA_MEMORY_EVAL_MODELS_DIR" ]; then \
		go test -v -count=1 -run TestRetrievalEvalRealLocalModels ./cmd/tea-memory; \
	fi

npm-stage: ## Build 4 Unix zero-CGO binaries and stage npm packages into dist/npm (override VERSION=x.y.z)
	@ver="$${VERSION:-0.1.0-dev}"; \
	mkdir -p dist/bin; \
	for target in darwin/arm64/darwin-arm64 darwin/amd64/darwin-x64 linux/amd64/linux-x64 linux/arm64/linux-arm64; do \
		goos="$${target%%/*}"; rest="$${target#*/}"; goarch="$${rest%%/*}"; id="$${rest#*/}"; \
		CGO_ENABLED=0 GOOS="$$goos" GOARCH="$$goarch" go build -trimpath -ldflags "-s -w -X main.version=$$ver" -o "dist/bin/tea-memory-$$id" ./cmd/tea-memory || exit 1; \
	done; \
	node scripts/stage-npm-packages.mjs --version "$$ver" --bin-dir dist/bin --out dist/npm

ci: vet build-check test-go test-ext guard secrets ## Run full local CI gate (vet, zero-CGO build, race tests, extension tests, tea-guard, gitleaks)
	@echo "local CI passed"
