/**
 * Loopback daemon HTTP client, discovery, standby/notice state, version-upgrade
 * restart, and shared types for the @futuretea/tea tea-memory extension
 * (Node.js built-ins only).
 */

import { execFile } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

export interface ExtensionContextLike {
  cwd?: string;
  ui?: { notify?: (message: string, level?: "info" | "warning" | "error") => void };
}

export interface TeaMemoryExtensionOptions {
  env?: NodeJS.ProcessEnv;
  dataDir?: string;
  binPath?: string;
  enabled?: boolean;
  expectedVersion?: string;
  autoRestartOnVersionMismatch?: boolean;
  standbyWhenUninitialized?: boolean;
  recallDedupTurns?: number;
  recallTimeoutMs?: number;
}

export type DaemonMeta = { pid: number; addr: string; token: string; version?: string };
export type RecalledMemory = { id: string; content: string; score: number };
export type PinnedRecall = { content: string; timestamp: number; memoryIds: string[] };
export type NotifyFn = (msg: string, level?: "info" | "warning" | "error") => void;
export type RequireDaemonFn = <T>(method: string, urlPath: string, body: unknown, timeoutMs?: number) => Promise<T | null>;

export interface SessionState {
  dataDir: string;
  env: NodeJS.ProcessEnv;
  binPath: string;
  expectedVersion: string;
  autoRestartOnVersionMismatch: boolean;
  standbyWhenUninitialized: boolean;
  recallDedupTurns: number;
  recallTimeoutMs?: number;
  paused: boolean;
  sessionEpoch: number;
  upgradeAttempted: boolean;
  upgradeInFlight: Promise<DaemonMeta | null> | null;
  lastRecallKey: string;
  lastRecalled: RecalledMemory[];
  lastRecallByWords: boolean;
  pinnedRecalls: Map<string, PinnedRecall>;
  notifiedIssues: Set<string>;
}

export const BASE_RECALL_TIMEOUT_MS = 2500;
export const DEFAULT_REWRITE_TIMEOUT_MS = 3000;
export const MIN_REWRITE_TIMEOUT_MS = 100;
export const MAX_REWRITE_TIMEOUT_MS = 30_000;
export const REWRITE_RECALL_HEADROOM_MS = 2000;
export const COMMAND_TIMEOUT_MS = 10_000;
export const UPGRADE_RESTART_TIMEOUT_MS = 25_000;
export const POLL_TIMEOUT_MS = 5_000;
export const POLL_INTERVAL_MS = 250;
export const LONG_OP_TIMEOUT_MS = 300_000;
export const DAEMON_UNAVAILABLE_CMD_MSG = "tea-memory daemon is unavailable (ensure `tea-memory` is on PATH).";
export const STANDBY_HINT_MSG = "tea-memory is in standby (not initialized yet). Run `tea-memory init` (or `/memory add <fact>`) to activate.";

const NOTICES_FILE = ".ext-notices.json";
const MAX_CONFIG_JSON_BYTES = 65_536;
const OPTION_KEYS = new Set([
  "env",
  "dataDir",
  "binPath",
  "enabled",
  "expectedVersion",
  "autoRestartOnVersionMismatch",
  "standbyWhenUninitialized",
  "recallDedupTurns",
  "recallTimeoutMs",
]);

export function normalizeExtensionOptions(envOrOpts?: NodeJS.ProcessEnv | TeaMemoryExtensionOptions): TeaMemoryExtensionOptions {
  if (!envOrOpts || envOrOpts === process.env) return { env: process.env };
  const rec = envOrOpts as Record<string, unknown>;
  const keys = Object.keys(rec);
  if (keys.length === 0) return { env: process.env };
  const allKnown = keys.every((k) => OPTION_KEYS.has(k));
  const validEnvField = !("env" in rec) || rec.env === undefined || (typeof rec.env === "object" && rec.env !== null);
  if (allKnown && validEnvField) {
    const opts = envOrOpts as TeaMemoryExtensionOptions;
    return { ...opts, env: opts.env ?? process.env };
  }
  return { env: envOrOpts as NodeJS.ProcessEnv };
}

export const sanitizeTerminal = (s: string) => s.replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g, "");
export const sleepMs = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export function resolveDataDir(env: NodeJS.ProcessEnv = process.env): string {
  const explicit = env.TEA_MEMORY_HOME?.trim() || env.TEA_MEMORY_DATA_DIR?.trim();
  return explicit || path.join(os.homedir(), ".tea-memory");
}

/**
 * Reports whether dataDir has any tea-memory runtime state (config, database,
 * or running daemon metadata) without creating directories or files.
 */
export function isMemoryInitialized(dataDir: string): boolean {
  for (const name of ["config.json", "memory.db", "daemon.json"]) {
    if (fs.existsSync(path.join(dataDir, name))) return true;
  }
  return false;
}

function readMemoryConfigSection(dataDir: string): Record<string, unknown> | null {
  const cfgPath = path.join(dataDir, "config.json");
  try {
    const st = fs.lstatSync(cfgPath);
    if (!st.isFile() || st.size > MAX_CONFIG_JSON_BYTES) return null;
    const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8")) as { memory?: unknown };
    if (!parsed || typeof parsed.memory !== "object" || parsed.memory === null || Array.isArray(parsed.memory)) return null;
    return parsed.memory as Record<string, unknown>;
  } catch {
    return null;
  }
}

function isDisabledModelSpec(raw: string): boolean {
  const low = raw.toLowerCase();
  return low === "disabled" || low === "none";
}

function hasConfiguredRewriteModel(mem: Record<string, unknown>, env: NodeJS.ProcessEnv): boolean {
  const envRewrite = env.TEA_MEMORY_REWRITE_MODEL?.trim() ?? "";
  const cfgRewrite = typeof mem.rewriteModel === "string" ? mem.rewriteModel.trim() : "";
  const rewriteSpec = envRewrite || cfgRewrite;
  if (rewriteSpec) return !isDisabledModelSpec(rewriteSpec);
  const envLLM = env.TEA_MEMORY_LLM_MODEL?.trim() ?? "";
  const cfgLLM = typeof mem.llmModel === "string" ? mem.llmModel.trim() : "";
  const llmSpec = envLLM || cfgLLM;
  return Boolean(llmSpec) && !isDisabledModelSpec(llmSpec);
}

function parseRewriteTimeoutMs(mem: Record<string, unknown>, env: NodeJS.ProcessEnv): number {
  const envRaw = env.TEA_MEMORY_REWRITE_TIMEOUT_MS?.trim() ?? "";
  const envNum = envRaw && /^\d+$/.test(envRaw) ? Number.parseInt(envRaw, 10) : 0;
  let val = DEFAULT_REWRITE_TIMEOUT_MS;
  if (envNum > 0) {
    val = envNum;
  } else if (typeof mem.rewriteTimeoutMs === "number" && Number.isFinite(mem.rewriteTimeoutMs) && mem.rewriteTimeoutMs > 0) {
    val = Math.floor(mem.rewriteTimeoutMs);
  }
  return Math.min(Math.max(val, MIN_REWRITE_TIMEOUT_MS), MAX_REWRITE_TIMEOUT_MS);
}

/**
 * Computes the extension HTTP timeout for POST /api/memories/retrieve so that
 * when query rewriting is enabled, a rewrite timeout still leaves sufficient
 * headroom for the daemon's fallback vector/lexical recall to complete cleanly.
 */
export function resolveRecallTimeoutMs(
  dataDir: string,
  env: NodeJS.ProcessEnv = process.env,
  explicitTimeoutMs?: number,
): number {
  if (typeof explicitTimeoutMs === "number" && Number.isFinite(explicitTimeoutMs)) {
    const floored = Math.floor(explicitTimeoutMs);
    if (floored > 0) return floored;
  }
  const mem = readMemoryConfigSection(dataDir);
  if (!mem || mem.queryRewriting !== true || !hasConfiguredRewriteModel(mem, env)) {
    return BASE_RECALL_TIMEOUT_MS;
  }
  return Math.max(BASE_RECALL_TIMEOUT_MS, parseRewriteTimeoutMs(mem, env) + REWRITE_RECALL_HEADROOM_MS);
}

function readPersistedNotices(dataDir: string): Record<string, boolean> {
  const filePath = path.join(dataDir, NOTICES_FILE);
  try {
    const st = fs.lstatSync(filePath);
    if (!st.isFile() || st.size > 4096) return {};
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8")) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const out: Record<string, boolean> = {};
    for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
      if (v === true) out[k] = true;
    }
    return out;
  } catch {
    return {};
  }
}

function writePersistedNotices(dataDir: string, notices: Record<string, boolean>): void {
  // Never create dataDir during read-only standby; refuse non-regular/symlinked target files.
  if (!fs.existsSync(dataDir)) return;
  const filePath = path.join(dataDir, NOTICES_FILE);
  let tmp = "";
  let createdTmp = false;
  try {
    try {
      if (!fs.lstatSync(filePath).isFile()) return;
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") return;
    }
    const nonce = crypto.randomBytes(6).toString("hex");
    tmp = path.join(dataDir, `.ext-notices-${process.pid}-${nonce}.tmp`);
    fs.writeFileSync(tmp, JSON.stringify(notices, null, 2) + "\n", { flag: "wx", mode: 0o600 });
    createdTmp = true;
    fs.chmodSync(tmp, 0o600);
    fs.renameSync(tmp, filePath);
  } catch {
    if (createdTmp) {
      try { fs.unlinkSync(tmp); } catch { return; }
    }
    return;
  }
}

export function hasPersistedNotice(dataDir: string, key: string): boolean {
  return readPersistedNotices(dataDir)[key] === true;
}

export function markPersistedNotice(dataDir: string, key: string): void {
  const cur = readPersistedNotices(dataDir);
  if (cur[key]) return;
  cur[key] = true;
  writePersistedNotices(dataDir, cur);
}

export function clearPersistedNotice(dataDir: string, key: string): void {
  const cur = readPersistedNotices(dataDir);
  if (!cur[key]) return;
  delete cur[key];
  writePersistedNotices(dataDir, cur);
}

interface ParsedSemver {
  major: number;
  minor: number;
  patch: number;
  pre: string[];
}

function parseReleaseSemver(raw?: string): ParsedSemver | null {
  const s = raw?.trim() ?? "";
  const m = /^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/.exec(s);
  if (!m) return null;
  const pre = m[4] ? m[4].split(".") : [];
  if (pre.some((id) => id.toLowerCase() === "dev")) return null;
  return { major: Number(m[1]), minor: Number(m[2]), patch: Number(m[3]), pre };
}

function comparePrerelease(a: string[], b: string[]): number {
  if (a.length === 0 && b.length === 0) return 0;
  if (a.length === 0) return 1;
  if (b.length === 0) return -1;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i += 1) {
    if (a[i] === b[i]) continue;
    const aNum = /^\d+$/.test(a[i]);
    const bNum = /^\d+$/.test(b[i]);
    if (aNum && bNum) return Number(a[i]) - Number(b[i]);
    if (aNum) return -1;
    if (bNum) return 1;
    return a[i] < b[i] ? -1 : 1;
  }
  return a.length - b.length;
}

export function isOlderDaemonVersion(runningVersion: string | undefined, expectedVersion: string | undefined): boolean {
  const expected = parseReleaseSemver(expectedVersion);
  if (!expected) return false;
  const trimmed = runningVersion?.trim() ?? "";
  if (!trimmed) return true;
  const running = parseReleaseSemver(trimmed);
  if (!running) return false;
  if (running.major !== expected.major) return running.major < expected.major;
  if (running.minor !== expected.minor) return running.minor < expected.minor;
  if (running.patch !== expected.patch) return running.patch < expected.patch;
  return comparePrerelease(running.pre, expected.pre) < 0;
}

function isLoopbackHost(addr: string): boolean {
  try {
    const h = new URL("http://" + addr).hostname.toLowerCase();
    return h === "127.0.0.1" || h === "localhost" || h === "::1" || h === "[::1]";
  } catch {
    return false;
  }
}

function readDaemonMeta(dataDir: string): DaemonMeta | null {
  try {
    const parsed = JSON.parse(fs.readFileSync(path.join(dataDir, "daemon.json"), "utf8")) as Partial<DaemonMeta>;
    if (!parsed.addr || !parsed.token || !isLoopbackHost(parsed.addr)) return null;
    const version = typeof parsed.version === "string" && parsed.version.trim() ? parsed.version.trim() : undefined;
    return { pid: Number(parsed.pid ?? 0), addr: parsed.addr, token: parsed.token, version };
  } catch {
    return null;
  }
}

export class DaemonRequestError extends Error {
  readonly statusCode: number;
  readonly reconnectable: boolean;

  constructor(message: string, statusCode: number, reconnectable: boolean) {
    super(message);
    this.statusCode = statusCode;
    this.reconnectable = reconnectable;
  }
}

export const isConflictError = (err: unknown) => err instanceof DaemonRequestError && err.statusCode === 409;

export function requestDaemonOnce<T>(meta: DaemonMeta, method: string, urlPath: string, body: unknown, timeoutMs: number): Promise<T> {
  return new Promise((resolve, reject) => {
    // Pass URL object directly so IPv6 loopback addresses like [::1] work natively in Node.
    const u = new URL("http://" + meta.addr + urlPath);
    const payload = body === undefined ? undefined : Buffer.from(JSON.stringify(body), "utf8");
    const headers: Record<string, string> = { "X-Tea-Memory-Token": meta.token };
    if (payload) {
      headers["Content-Type"] = "application/json";
      headers["Content-Length"] = String(payload.length);
    }
    const req = http.request(u, { method, headers, timeout: timeoutMs }, (res) => {
      const chunks: Buffer[] = [];
      let total = 0;
      let oversized = false;
      res.on("data", (c: Buffer) => {
        total += c.length;
        if (total > 4 * 1024 * 1024) {
          oversized = true;
          res.destroy();
          reject(new DaemonRequestError("tea-memory response exceeded 4 MiB limit", res.statusCode ?? 500, false));
          return;
        }
        chunks.push(c);
      });
      res.on("end", () => {
        if (oversized) return;
        const text = Buffer.concat(chunks).toString("utf8");
        const code = res.statusCode ?? 500;
        if (code >= 400) {
          reject(new DaemonRequestError(`tea-memory HTTP ${code}: ${sanitizeTerminal(text.slice(0, 200))}`, code, code === 401));
          return;
        }
        if (!text.trim()) {
          resolve({} as T);
          return;
        }
        try {
          resolve(JSON.parse(text) as T);
        } catch (err) {
          reject(err);
        }
      });
    });
    req.on("timeout", () => req.destroy(new DaemonRequestError("tea-memory request timed out", 0, false)));
    req.on("error", (err) => {
      reject(err instanceof DaemonRequestError ? err : new DaemonRequestError(err.message, 0, true));
    });
    if (payload) req.write(payload);
    req.end();
  });
}

function resolveBinaryCommand(state: SessionState): string {
  return state.env.TEA_MEMORY_BIN?.trim() || state.binPath || "tea-memory";
}

function spawnAndReadDaemonMeta(state: SessionState, timeoutMs: number): Promise<DaemonMeta | null> {
  const bin = resolveBinaryCommand(state);
  return new Promise((resolve) => {
    execFile(bin, ["--data-dir", state.dataDir, "status", "--json"], { timeout: Math.min(timeoutMs, COMMAND_TIMEOUT_MS), windowsHide: true }, () => {
      resolve(readDaemonMeta(state.dataDir));
    });
  });
}

function restartDaemonAndReadMeta(state: SessionState): Promise<{ meta: DaemonMeta | null; error?: string }> {
  const bin = resolveBinaryCommand(state);
  return new Promise((resolve) => {
    // Allow Go's full graceful drain (5s shutdown + 15s flock wait) plus respawn (5s)
    // so `daemon restart` is never killed mid-drain leaving the daemon stopped.
    execFile(bin, ["--data-dir", state.dataDir, "daemon", "restart", "--json"], { timeout: UPGRADE_RESTART_TIMEOUT_MS, windowsHide: true }, (err) => {
      const fresh = readDaemonMeta(state.dataDir);
      resolve(err ? { meta: fresh, error: err.message.replace(/\s+/g, " ").trim() } : { meta: fresh });
    });
  });
}

async function ensureFreshDaemonVersion(
  state: SessionState, meta: DaemonMeta, onUpgradeFailed?: (reason: string) => void,
): Promise<DaemonMeta> {
  if (!state.autoRestartOnVersionMismatch || !isOlderDaemonVersion(meta.version, state.expectedVersion)) {
    return meta;
  }
  if (state.upgradeInFlight) {
    return (await state.upgradeInFlight) ?? meta;
  }
  if (state.upgradeAttempted) return meta;
  state.upgradeAttempted = true;
  state.upgradeInFlight = (async () => {
    const res = await restartDaemonAndReadMeta(state);
    if (!res.error && res.meta && !isOlderDaemonVersion(res.meta.version, state.expectedVersion)) {
      return res.meta;
    }
    const reason = res.error || `daemon remained at version ${res.meta?.version || "unknown"} (expected ${state.expectedVersion})`;
    onUpgradeFailed?.(reason);
    return res.meta ?? meta;
  })();
  try {
    return (await state.upgradeInFlight) ?? meta;
  } finally {
    state.upgradeInFlight = null;
  }
}

export async function callDaemonWithMeta<T>(
  state: SessionState, method: string, urlPath: string, body: unknown, timeoutMs: number, onUpgradeFailed?: (reason: string) => void,
): Promise<{ data: T; meta: DaemonMeta } | null> {
  let meta = readDaemonMeta(state.dataDir) ?? await spawnAndReadDaemonMeta(state, timeoutMs);
  if (!meta) return null;
  meta = await ensureFreshDaemonVersion(state, meta, onUpgradeFailed);
  try {
    return { data: await requestDaemonOnce<T>(meta, method, urlPath, body, timeoutMs), meta };
  } catch (err) {
    // Recover once from stale daemon.json (reboot/SIGKILL) or rotated per-launch bearer token.
    if (err instanceof DaemonRequestError && err.reconnectable) {
      const refreshed = await spawnAndReadDaemonMeta(state, timeoutMs);
      if (refreshed) return { data: await requestDaemonOnce<T>(refreshed, method, urlPath, body, timeoutMs), meta: refreshed };
    }
    throw err;
  }
}

export async function callDaemon<T>(
  state: SessionState, method: string, urlPath: string, body: unknown, timeoutMs: number, onUpgradeFailed?: (reason: string) => void,
): Promise<T | null> {
  return (await callDaemonWithMeta<T>(state, method, urlPath, body, timeoutMs, onUpgradeFailed))?.data ?? null;
}
