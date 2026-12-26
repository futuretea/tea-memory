/**
 * @futuretea/tea-memory Node.js entrypoint.
 *
 * Resolves the platform-matched zero-CGO tea-memory binary from npm
 * optionalDependencies and exposes the pre-wired @futuretea/tea extension.
 */

import fs from "node:fs";
import { createRequire } from "node:module";

import {
  extractText,
  isMemoryInitialized,
  isOlderDaemonVersion,
  normalizeExtensionOptions,
  normalizeGitRemoteUrl,
  registerTeaMemoryExtension as registerBaseExtension,
  resolveDataDir,
  resolveProjectId,
  resolveProjectScope,
  resolveRecallTimeoutMs,
} from "./ext/tea-memory-ext.mjs";

const requireFromHere = createRequire(import.meta.url);
const pkgJson = JSON.parse(fs.readFileSync(new URL("./package.json", import.meta.url), "utf8"));

export const PACKAGE_VERSION = String(pkgJson.version ?? "");

export const SUPPORTED_TARGETS = Object.freeze([
  Object.freeze({ os: "darwin", cpu: "arm64", pkg: "@futuretea/tea-memory-darwin-arm64", goos: "darwin", goarch: "arm64" }),
  Object.freeze({ os: "darwin", cpu: "x64", pkg: "@futuretea/tea-memory-darwin-x64", goos: "darwin", goarch: "amd64" }),
  Object.freeze({ os: "linux", cpu: "x64", pkg: "@futuretea/tea-memory-linux-x64", goos: "linux", goarch: "amd64" }),
  Object.freeze({ os: "linux", cpu: "arm64", pkg: "@futuretea/tea-memory-linux-arm64", goos: "linux", goarch: "arm64" }),
]);

export {
  extractText,
  isMemoryInitialized,
  isOlderDaemonVersion,
  normalizeGitRemoteUrl,
  resolveDataDir,
  resolveProjectId,
  resolveProjectScope,
  resolveRecallTimeoutMs,
};

function defaultResolvePkg(specifier) {
  return requireFromHere.resolve(specifier);
}

/**
 * Resolves the executable path for the tea-memory binary:
 * 1. Explicit `TEA_MEMORY_BIN` environment override.
 * 2. Platform-matched optionalDependency package (`@futuretea/tea-memory-<os>-<cpu>`).
 * 3. `null` when unavailable for the current platform.
 */
export function resolveBinaryPath(opts = {}) {
  const env = opts.env ?? process.env;
  const override = env.TEA_MEMORY_BIN?.trim();
  if (override) return override;

  const platform = opts.platform ?? process.platform;
  const arch = opts.arch ?? process.arch;
  const target = SUPPORTED_TARGETS.find((t) => t.os === platform && t.cpu === arch);
  if (!target) return null;

  const resolver = opts.resolvePkg ?? defaultResolvePkg;
  try {
    const resolved = resolver(`${target.pkg}/bin/tea-memory`);
    return fs.existsSync(resolved) ? resolved : null;
  } catch {
    return null;
  }
}

/**
 * Registers the tea-memory extension on a @futuretea/tea host API, defaulting
 * `binPath` to the bundled platform binary, `expectedVersion` to this
 * package's version for automatic smooth daemon upgrades, and
 * `standbyWhenUninitialized` to `true` so uninitialized workspaces stay quiet.
 */
export function registerTeaMemoryExtension(pi, envOrOpts) {
  const opts = normalizeExtensionOptions(envOrOpts);
  const env = opts.env ?? process.env;
  const binPath = opts.binPath ?? resolveBinaryPath({ env }) ?? undefined;
  const expectedVersion = opts.expectedVersion ?? PACKAGE_VERSION;
  const standbyWhenUninitialized = opts.standbyWhenUninitialized ?? true;
  return registerBaseExtension(pi, { ...opts, env, binPath, expectedVersion, standbyWhenUninitialized });
}

export default registerTeaMemoryExtension;
