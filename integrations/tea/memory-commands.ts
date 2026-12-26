/**
 * /memory TUI command handlers and sleep-run polling for the @futuretea/tea
 * tea-memory extension (Node.js built-ins only).
 */

import {
  COMMAND_TIMEOUT_MS,
  DAEMON_UNAVAILABLE_CMD_MSG,
  LONG_OP_TIMEOUT_MS,
  POLL_INTERVAL_MS,
  POLL_TIMEOUT_MS,
  STANDBY_HINT_MSG,
  callDaemon,
  callDaemonWithMeta,
  isConflictError,
  isMemoryInitialized,
  requestDaemonOnce,
  resolveRecallTimeoutMs,
  sanitizeTerminal,
  sleepMs,
} from "./daemon-client.ts";
import type {
  DaemonMeta,
  ExtensionContextLike,
  NotifyFn,
  RequireDaemonFn,
  SessionState,
} from "./daemon-client.ts";
import type { ProjectScope } from "./project-id.ts";

interface SleepRun {
  id: string;
  status: string;
  archivedExact?: number;
  archivedExpired?: number;
  archivedSimilarity?: number;
  archivedLlm?: number;
  error?: string;
}

interface SleepPreviewReport {
  examined?: number;
  archiveProposed?: Array<{ id: string; content: string; reason: string; mergedInto?: string }>;
  synthesisProposed?: Array<{ content: string; durability?: string; sourceIds?: string[] }>;
  skipped?: string;
}

export const MEMORY_SUBCOMMANDS = [
  { value: "search", label: "search <query>" },
  { value: "add", label: "add <content>" },
  { value: "list", label: "list [limit]" },
  { value: "last", label: "last" },
  { value: "pause", label: "pause" },
  { value: "resume", label: "resume" },
  { value: "status", label: "status" },
  { value: "sleep", label: "sleep [status|preview|run]" },
  { value: "doctor", label: "doctor" },
];

const PREVIEW_DETAIL_LIMIT = 5;

function formatSleepPreview(r: SleepPreviewReport): string {
  if (r.skipped) return `Sleep preview skipped: ${r.skipped}`;
  const archives = r.archiveProposed ?? [];
  const synths = r.synthesisProposed ?? [];
  const lines = [`Sleep preview: examined=${r.examined ?? 0} archive=${archives.length} synthesis=${synths.length}`];
  if (archives.length > 0) {
    lines.push("Archive proposals:");
    for (const p of archives.slice(0, PREVIEW_DETAIL_LIMIT)) {
      const reason = p.mergedInto ? `${p.reason} -> ${p.mergedInto}` : p.reason;
      lines.push(`- (${p.id}) [${reason}] ${p.content.replace(/\s+/g, " ").trim()}`);
    }
    if (archives.length > PREVIEW_DETAIL_LIMIT) lines.push(`... and ${archives.length - PREVIEW_DETAIL_LIMIT} more`);
  }
  if (synths.length > 0) {
    lines.push("Synthesis proposals:");
    for (const s of synths.slice(0, PREVIEW_DETAIL_LIMIT)) {
      lines.push(`- [${s.durability || "permanent"}] ${s.content.replace(/\s+/g, " ").trim()}`);
    }
    if (synths.length > PREVIEW_DETAIL_LIMIT) lines.push(`... and ${synths.length - PREVIEW_DETAIL_LIMIT} more`);
  }
  return lines.join("\n");
}

async function lookupSleepRun(meta: DaemonMeta, runId: string, lastRun?: SleepRun): Promise<SleepRun | undefined> {
  if (lastRun?.id === runId) return lastRun;
  const runsResp = await requestDaemonOnce<{ runs?: SleepRun[] }>(meta, "GET", "/api/memories/sleep/runs?limit=20", undefined, POLL_TIMEOUT_MS);
  return runsResp.runs?.find((r) => r.id === runId);
}

function notifySleepOutcome(found: SleepRun, notify: NotifyFn): void {
  const level = found.status === "failed" ? "error" : found.status === "cancelled" ? "warning" : "info";
  const errSuffix = found.status === "failed" && found.error ? ` (${found.error})` : "";
  notify(
    `Sleep run ${found.id} [${found.status}]: exact=${found.archivedExact ?? 0} expired=${found.archivedExpired ?? 0} sim=${found.archivedSimilarity ?? 0} llm=${found.archivedLlm ?? 0}${errSuffix}`,
    level,
  );
}

async function pollSleepRun(meta: DaemonMeta, runId: string, notify: NotifyFn): Promise<void> {
  const deadline = Date.now() + LONG_OP_TIMEOUT_MS;
  let stuckChecks = 0;
  while (Date.now() < deadline) {
    let st: { sleeping?: boolean; currentRunId?: string; lastRun?: SleepRun };
    try {
      // Poll directly on the bound daemon meta without auto-respawning a stopped daemon.
      st = await requestDaemonOnce(meta, "GET", "/api/memories/sleep/status", undefined, POLL_TIMEOUT_MS);
    } catch {
      return notify(`Daemon stopped or restarted while sleep run ${runId} was running.`, "warning");
    }
    if (st.sleeping && st.currentRunId === runId) {
      stuckChecks = 0;
      await sleepMs(POLL_INTERVAL_MS);
      continue;
    }
    let found: SleepRun | undefined;
    try {
      found = await lookupSleepRun(meta, runId, st.lastRun);
    } catch {
      return notify(`Daemon stopped or restarted while sleep run ${runId} was running.`, "warning");
    }
    if (found && found.status !== "running") return notifySleepOutcome(found, notify);
    stuckChecks += 1;
    if (stuckChecks >= 2) {
      return notify(`Sleep run ${runId} is no longer active without a terminal status; check /memory sleep status.`, "warning");
    }
    await sleepMs(POLL_INTERVAL_MS);
  }
  notify(`Sleep run ${runId} is still running in daemon; check /memory sleep status.`);
}

async function runMemorySearchCmd(state: SessionState, restText: string, scope: ProjectScope, requireDaemon: RequireDaemonFn, notify: NotifyFn): Promise<void> {
  if (!restText) return notify("Usage: /memory search <query>", "warning");
  const body: Record<string, unknown> = { query: restText, projectId: scope.projectId, limit: 8 };
  if (scope.projectAliases.length > 0) body.projectAliases = scope.projectAliases;
  const timeoutMs = Math.max(COMMAND_TIMEOUT_MS, resolveRecallTimeoutMs(state.dataDir, state.env, state.recallTimeoutMs));
  const res = await requireDaemon<{ results?: Array<{ id: string; content: string; score: number }>; byWords?: boolean; warning?: string }>(
    "POST", "/api/memories/search", body, timeoutMs,
  );
  if (!res) return;
  const items = res.results ?? [];
  if (items.length === 0) return notify(res.warning ? `No matches (${res.warning})` : "No matching memories.");
  const mode = res.byWords ? "words" : "vector";
  notify(items.map((m, i) => `${i + 1}. [${mode} ${m.score.toFixed(2)}] (${m.id}) ${m.content}`).join("\n"));
}

async function runMemoryAddCmd(restText: string, scope: ProjectScope, requireDaemon: RequireDaemonFn, notify: NotifyFn): Promise<void> {
  if (!restText) return notify("Usage: /memory add <content>", "warning");
  const res = await requireDaemon<{ memory?: { id: string }; vectorStored?: boolean; warning?: string }>(
    "POST", "/api/memories", { content: restText, projectId: scope.projectId, agentId: "tea", metadata: { source: "manual" } },
  );
  if (res) notify(`Saved memory ${res.memory?.id ?? ""} (vector=${Boolean(res.vectorStored)})${res.warning ? ` (${res.warning})` : ""}`);
}

async function runMemoryListCmd(limitArg: string | undefined, requireDaemon: RequireDaemonFn, notify: NotifyFn): Promise<void> {
  const limit = Math.min(Math.max(Number.parseInt(limitArg ?? "10", 10) || 10, 1), 50);
  const res = await requireDaemon<{ items?: Array<{ id: string; content: string }>; total?: number }>("GET", `/api/memories?limit=${limit}`, undefined);
  if (!res) return;
  const items = res.items ?? [];
  if (items.length === 0) return notify("No memories stored.");
  notify(`Memories (${items.length}/${res.total ?? items.length}):\n${items.map((m) => `- (${m.id}) ${m.content}`).join("\n")}`);
}

async function runMemorySleepRun(state: SessionState, notify: NotifyFn, onUpgradeFailed: (reason: string) => void): Promise<void> {
  try {
    const started = await callDaemonWithMeta<{ runId?: string; run?: SleepRun }>(state, "POST", "/api/memories/sleep/run", {}, COMMAND_TIMEOUT_MS, onUpgradeFailed);
    if (!started) return notify(DAEMON_UNAVAILABLE_CMD_MSG, "warning");
    const runId = started.data.runId || started.data.run?.id;
    if (!runId) return notify("Sleep run started.");
    await pollSleepRun(started.meta, runId, notify);
  } catch (err) {
    if (isConflictError(err)) return notify("Sleep or rebuild job is already running; check /memory sleep status.", "warning");
    throw err;
  }
}

async function runMemorySleepCmd(state: SessionState, action: string, requireDaemon: RequireDaemonFn, notify: NotifyFn, onUpgradeFailed: (reason: string) => void): Promise<void> {
  if (action === "status") {
    const st = await requireDaemon<{ sleeping?: boolean; nextRunDate?: string; archiveCount?: number }>("GET", "/api/memories/sleep/status", undefined);
    if (st) notify(`Sleep: active=${Boolean(st.sleeping)} nextRun=${st.nextRunDate ?? "-"} archive=${st.archiveCount ?? 0}`);
    return;
  }
  if (action === "preview") {
    try {
      const p = await requireDaemon<{ report?: SleepPreviewReport }>("POST", "/api/memories/sleep/preview", {}, LONG_OP_TIMEOUT_MS);
      if (p) notify(formatSleepPreview(p.report ?? {}));
    } catch (err) {
      if (isConflictError(err)) return notify("Sleep preview blocked: rebuild or sleep job is already running.", "warning");
      throw err;
    }
    return;
  }
  if (action === "run") return runMemorySleepRun(state, notify, onUpgradeFailed);
  notify("Usage: /memory sleep [status|preview|run]", "warning");
}

function runMemoryLastCmd(state: SessionState, notify: NotifyFn): void {
  if (state.lastRecalled.length === 0) return notify("No memories were recalled on the last turn.");
  const mode = state.lastRecallByWords ? "words" : "vector";
  const rows = state.lastRecalled.map((m, i) => `${i + 1}. [${Number(m.score ?? 0).toFixed(2)}] (${m.id}) ${m.content.replace(/\s+/g, " ").trim()}`);
  notify(`Last turn recalled ${rows.length} (${mode}):\n${rows.join("\n")}\nTip: run \`tea-memory delete <id>\` to remove a stale memory.`);
}

async function runMemoryStatusCmd(state: SessionState, requireDaemon: RequireDaemonFn, notify: NotifyFn): Promise<void> {
  const st = await requireDaemon<{ ready?: boolean; activeEmbeddingModel?: string; needsRebuild?: boolean; extractHealth?: { consecutiveErrors?: number; lastError?: string } }>("GET", "/api/memories/status", undefined);
  const stats = st ? await requireDaemon<{ total?: number; withVectors?: number; archiveTotal?: number }>("GET", "/api/memories/stats", undefined) : null;
  if (st && stats) {
    const eh = st.extractHealth?.consecutiveErrors ? ` extractWarn=${st.extractHealth.consecutiveErrors} (${st.extractHealth.lastError ?? "failed"})` : "";
    const paused = state.paused ? " paused=true" : "";
    notify(`tea-memory ready=${Boolean(st.ready)} total=${stats.total ?? 0} vectors=${stats.withVectors ?? 0} archive=${stats.archiveTotal ?? 0} model=${st.activeEmbeddingModel || "none"} needsRebuild=${Boolean(st.needsRebuild)}${paused}${eh}`);
  }
}

const STANDBY_GATED_SUBCOMMANDS = new Set(["search", "list", "sleep", "status", "doctor"]);

async function dispatchMemorySubcommand(
  state: SessionState, sub: string, rest: string[], restText: string, scope: ProjectScope,
  requireDaemon: RequireDaemonFn, notify: NotifyFn, onUpgradeFailed: (reason: string) => void,
): Promise<void> {
  switch (sub) {
    case "search": return await runMemorySearchCmd(state, restText, scope, requireDaemon, notify);
    case "add": return await runMemoryAddCmd(restText, scope, requireDaemon, notify);
    case "list": return await runMemoryListCmd(rest[0], requireDaemon, notify);
    case "last": return runMemoryLastCmd(state, notify);
    case "pause":
      state.paused = true;
      return notify("tea-memory paused for this session (auto-recall and extraction disabled). Run `/memory resume` to re-enable.");
    case "resume":
      state.paused = false;
      return notify("tea-memory resumed for this session.");
    case "sleep": return await runMemorySleepCmd(state, (rest[0] ?? "status").toLowerCase(), requireDaemon, notify, onUpgradeFailed);
    case "status":
    case "doctor": return await runMemoryStatusCmd(state, requireDaemon, notify);
    default: notify("Usage: /memory [search <q> | add <text> | list | last | pause | resume | status | sleep [status|preview|run] | doctor]", "warning");
  }
}

export async function handleMemoryCommand(
  state: SessionState, args: string, scope: ProjectScope, ctx: ExtensionContextLike, onUpgradeFailed: (reason: string) => void,
): Promise<void> {
  const notify: NotifyFn = (msg, level = "info") => ctx.ui?.notify?.(sanitizeTerminal(msg), level);
  const requireDaemon: RequireDaemonFn = async <T>(method: string, urlPath: string, body: unknown, timeoutMs = COMMAND_TIMEOUT_MS) => {
    const res = await callDaemon<T>(state, method, urlPath, body, timeoutMs, onUpgradeFailed);
    if (!res) notify(DAEMON_UNAVAILABLE_CMD_MSG, "warning");
    return res;
  };
  const trimmed = args.trim();
  const [subRaw = "status", ...rest] = trimmed ? trimmed.split(/\s+/) : ["status"];
  const sub = subRaw.toLowerCase();
  const restText = trimmed.slice(subRaw.length).trim();
  if (STANDBY_GATED_SUBCOMMANDS.has(sub) && state.standbyWhenUninitialized && !isMemoryInitialized(state.dataDir)) {
    return notify(STANDBY_HINT_MSG, "info");
  }
  try {
    await dispatchMemorySubcommand(state, sub, rest, restText, scope, requireDaemon, notify, onUpgradeFailed);
  } catch (err) {
    notify(`tea-memory error: ${err instanceof Error ? err.message : String(err)}`, "error");
  }
}
