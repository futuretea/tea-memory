# `@futuretea/tea-memory`

Local semantic memory service (zero-CGO Go binary + `@futuretea/tea` extension) packaged with platform-specific `optionalDependencies` for macOS (`arm64`, `x64`) and Linux (`x64`, `arm64`).

## Embedding in `@futuretea/tea`

```ts
import { registerTeaMemoryExtension } from "@futuretea/tea-memory";

// Automatically resolves the bundled platform binary, stays silently in standby
// when ~/.tea-memory is not yet initialized, and smoothly upgrades older running
// background daemons on version bumps.
registerTeaMemoryExtension(pi);
```

Optional host overrides:

```ts
registerTeaMemoryExtension(pi, {
  dataDir: "/custom/tea-memory-dir",
  enabled: true,
  autoRestartOnVersionMismatch: true,
  standbyWhenUninitialized: true,
});
```

Inside a session, use `/memory last` to inspect recalled memories, `/memory pause` / `/memory resume` to toggle session-only incognito mode, or `/memory add <fact>` to save a memory and activate immediately.

## CLI Usage

```bash
tea-memory init
tea-memory doctor
tea-memory mcp
```

Set `TEA_MEMORY_BIN` to override the resolved platform binary path.

## License

MIT — see `LICENSE` and `THIRD_PARTY_NOTICES.md`.
