#!/usr/bin/env node
/**
 * Thin CLI shim forwarding directly to the platform-matched tea-memory binary,
 * relaying termination signals cleanly so long-lived `serve`/`mcp` processes
 * are never orphaned.
 */

import { spawn } from "node:child_process";

import { resolveBinaryPath } from "../index.mjs";

const bin = resolveBinaryPath();
if (!bin) {
  process.stderr.write(
    `tea-memory: no prebuilt binary found for ${process.platform}-${process.arch}.\n` +
      "Install from source (`go install github.com/futuretea/tea-memory/cmd/tea-memory@latest`) or set TEA_MEMORY_BIN.\n",
  );
  process.exit(1);
}

const child = spawn(bin, process.argv.slice(2), { stdio: "inherit" });
const forwardedSignals = ["SIGINT", "SIGTERM", "SIGHUP"];
const handlers = forwardedSignals.map((sig) => {
  const fn = () => {
    if (child.exitCode !== null || child.signalCode !== null) return;
    try {
      child.kill(sig);
    } catch (err) {
      if (err && err.code !== "ESRCH") {
        process.stderr.write(`tea-memory: failed to forward ${sig}: ${err.message}\n`);
      }
    }
  };
  process.on(sig, fn);
  return [sig, fn];
});

const cleanup = () => {
  for (const [sig, fn] of handlers) process.off(sig, fn);
};

child.on("error", (err) => {
  cleanup();
  process.stderr.write(`tea-memory: failed to launch ${bin}: ${err.message}\n`);
  process.exit(1);
});

child.on("exit", (code, signal) => {
  cleanup();
  if (signal) {
    process.kill(process.pid, signal);
    return;
  }
  process.exit(code ?? 0);
});
