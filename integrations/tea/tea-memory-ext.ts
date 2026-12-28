/**
 * Lightweight @futuretea/tea extension for tea-memory.
 *
 * Design invariants:
 * - Zero external npm dependencies (Node.js built-ins only).
 * - Never mutates systemPrompt in before_agent_start (obeys tea's
 *   no-before-agent-start-system-prompt & prompt-cache prefix invariants).
 * - Pins recalled memories in place after their originating user turn inside
 *   pi.on("context") as non-persisted display:false messages so multi-turn and
 *   intra-turn tool-call prompt cache prefixes remain byte-identical, and runs
 *   background extraction on pi.on("agent_end").
 * - Communicates with the loopback daemon using 0600 daemon.json bearer auth;
 *   never invokes shell=true and never logs tokens.
 */

import {
  DaemonRequestError, callDaemon, clearPersistedNotice, hasPersistedNotice, isMemoryInitialized,
  isOlderDaemonVersion, markPersistedNotice, normalizeExtensionOptions, resolveDataDir, resolveRecallTimeoutMs, sanitizeTerminal,
} from "./daemon-client.ts";
import type { ExtensionContextLike, PinnedRecall, RecalledMemory, SessionState, TeaMemoryExtensionOptions } from "./daemon-client.ts";
import { MEMORY_SUBCOMMANDS, handleMemoryCommand } from "./memory-commands.ts";
import { normalizeGitRemoteUrl, resolveProjectId, resolveProjectScope } from "./project-id.ts";
import type { ProjectScope } from "./project-id.ts";

export { isMemoryInitialized, isOlderDaemonVersion, normalizeExtensionOptions, normalizeGitRemoteUrl, resolveDataDir, resolveProjectId, resolveProjectScope, resolveRecallTimeoutMs };
export type { ExtensionContextLike, PinnedRecall, ProjectScope, TeaMemoryExtensionOptions };

export interface ContextMessageLike {
  role?: string;
  customType?: string;
  content?: unknown;
  timestamp?: number;
  stopReason?: string;
  display?: boolean;
  details?: Record<string, unknown>;
}

export interface ExtensionAPILike {
  on(event: string, handler: (event: Record<string, unknown>, ctx: ExtensionContextLike) => unknown): void;
  registerCommand(
    name: string,
    opts: {
      description: string;
      getArgumentCompletions?: (prefix: string) => Array<{ value: string; label?: string }> | null;
      handler: (args: string, ctx: ExtensionContextLike) => Promise<void> | void;
    },
  ): void;
}

type ExtractResponse = { created?: unknown[]; deleted?: unknown[]; skipped?: string };

interface RetrieveResponse {
  context?: string;
  usedMemories?: RecalledMemory[];
  byWords?: boolean;
  noEmbeddingModel?: boolean;
  warning?: string;
  skipped?: string;
}

const EXTRACT_TIMEOUT_MS = 30_000;
const MAX_DAEMON_REQUEST_BYTES = 4 * 1024 * 1024;
const DEFAULT_RECALL_DEDUP_TURNS = 5;
const TRANSIENT_BACKFILL_WARNING = "vectors are being backfilled in the background";
const DAEMON_UNAVAILABLE_HINT = "tea-memory: daemon is unavailable; recall/extraction skipped. Run `tea-memory doctor` to diagnose.";

export function extractText(content: unknown): string {
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const item of content) {
    if (typeof item === "string") parts.push(item);
    else if (item && typeof item === "object") {
      const rec = item as Record<string, unknown>;
      if (rec.type === "text" && typeof rec.text === "string") parts.push(rec.text);
    }
  }
  return parts.join("\n").trim();
}

function hasToolCall(message: ContextMessageLike): boolean {
  return Array.isArray(message.content) && message.content.some((part) => part?.type === "toolCall");
}

function hasPendingToolTail(messages: ContextMessageLike[]): boolean {
  const last = messages.at(-1);
  return last?.role === "toolResult" || last?.role === "tool" || (last?.role === "assistant" && hasToolCall(last));
}

function clearRecallState(state: SessionState): void {
  state.lastRecallKey = "";
  state.lastRecalled = [];
  state.lastRecallByWords = false;
}

const isStandby = (state: SessionState) => state.standbyWhenUninitialized && !isMemoryInitialized(state.dataDir);

function notifyDegradedOnce(state: SessionState, ctx: ExtensionContextLike | undefined, key: string, msg: string): void {
  if (state.notifiedIssues.has(key)) return;
  state.notifiedIssues.add(key);
  ctx?.ui?.notify?.(sanitizeTerminal(msg), "warning");
}

function notifySetupOnce(state: SessionState, ctx: ExtensionContextLike | undefined, key: string, msg: string): void {
  if (state.notifiedIssues.has(key) || hasPersistedNotice(state.dataDir, key)) return;
  state.notifiedIssues.add(key);
  markPersistedNotice(state.dataDir, key);
  ctx?.ui?.notify?.(sanitizeTerminal(msg), "warning");
}

function notifyUpgradeFailed(state: SessionState, ctx: ExtensionContextLike | undefined): (reason: string) => void {
  return (reason) => {
    const ver = state.expectedVersion.replace(/^v/i, "");
    notifyDegradedOnce(
      state,
      ctx,
      "daemon:upgrade-failed",
      `tea-memory: automatic daemon restart to v${ver} failed (${reason}). Run \`tea-memory daemon restart\`.`,
    );
  };
}

function turnPinKey(idx: number, msg: ContextMessageLike, text: string): string {
  const ts = typeof msg.timestamp === "number" ? String(msg.timestamp) : "";
  return `${idx}\0${ts}\0${text}`;
}

function findActiveUserTurn(messages: ContextMessageLike[]): { idx: number; msg: ContextMessageLike; text: string } | null {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const role = messages[i]?.role;
    if (role === "assistant") return null;
    if (role !== "user") continue;
    const text = extractText(messages[i].content);
    return text ? { idx: i, msg: messages[i], text } : null;
  }
  return null;
}

function applyPinnedRecalls(filtered: ContextMessageLike[], pinned: Map<string, PinnedRecall>): ContextMessageLike[] | null {
  if (pinned.size === 0) return null;
  const out: ContextMessageLike[] = [];
  const matchedKeys = new Set<string>();
  for (let i = 0; i < filtered.length; i += 1) {
    const m = filtered[i];
    out.push(m);
    if (m?.role !== "user") continue;
    const key = turnPinKey(i, m, extractText(m.content));
    const hit = pinned.get(key);
    if (!hit) continue;
    matchedKeys.add(key);
    out.push({
      role: "custom",
      customType: "tea-memory-recall",
      content: hit.content,
      display: false,
      timestamp: hit.timestamp,
    });
  }
  // Drop entries invalidated by compaction or branch rewind while preserving active turns.
  for (const k of pinned.keys()) {
    if (!matchedKeys.has(k)) pinned.delete(k);
  }
  return matchedKeys.size > 0 ? out : null;
}

function handleRecallDiagnostics(state: SessionState, ctx: ExtensionContextLike, res: RetrieveResponse): void {
  if (res.skipped) return;
  if (res.noEmbeddingModel) {
    const detail = res.warning || "no embedding model configured";
    notifySetupOnce(state, ctx, "recall:no-model", `tea-memory: semantic recall using lexical fallback (${detail}). Run \`tea-memory init\` or \`tea-memory doctor\` to set up a local model.`);
    return;
  }
  clearPersistedNotice(state.dataDir, "recall:no-model");
  if (res.warning && res.warning !== TRANSIENT_BACKFILL_WARNING) {
    notifyDegradedOnce(state, ctx, "recall:degraded", `tea-memory: semantic recall degraded (${res.warning}). Run \`tea-memory doctor\` to inspect.`);
  }
}

function replayPinned(filtered: ContextMessageLike[], pinned: Map<string, PinnedRecall>): { messages: ContextMessageLike[] } | undefined {
  const replayed = applyPinnedRecalls(filtered, pinned);
  return replayed ? { messages: replayed } : undefined;
}

function collectRecentRecalledIds(
  filtered: ContextMessageLike[],
  activeUserIdx: number,
  pinned: Map<string, PinnedRecall>,
  windowTurns: number,
): string[] {
  if (windowTurns <= 0 || pinned.size === 0) return [];
  const excluded = new Set<string>();
  let seenUserTurns = 0;
  for (let i = activeUserIdx - 1; i >= 0 && seenUserTurns < windowTurns; i -= 1) {
    const m = filtered[i];
    if (m?.role !== "user") continue;
    seenUserTurns += 1;
    const hit = pinned.get(turnPinKey(i, m, extractText(m.content)));
    if (!hit) continue;
    for (const id of hit.memoryIds) {
      if (id) excluded.add(id);
    }
  }
  return Array.from(excluded);
}

async function fetchAndPinRecall(
  state: SessionState, ctx: ExtensionContextLike, text: string, scope: ProjectScope, excludeIds: string[], pinKey: string, recallKey: string, epoch: number,
): Promise<void> {
  const payload: Record<string, unknown> = {
    message: text,
    projectId: scope.projectId,
    agentId: "tea",
    auto: true,
  };
  if (scope.projectAliases.length > 0) payload.projectAliases = scope.projectAliases;
  if (excludeIds.length > 0) payload.excludeIds = excludeIds;
  try {
    const recallTimeoutMs = resolveRecallTimeoutMs(state.dataDir, state.env, state.recallTimeoutMs);
    const res = await callDaemon<RetrieveResponse>(
      state, "POST", "/api/memories/retrieve", payload, recallTimeoutMs, notifyUpgradeFailed(state, ctx),
    );
    if (state.sessionEpoch !== epoch) return;
    if (!res) {
      clearRecallState(state);
      notifyDegradedOnce(state, ctx, "daemon:unavailable", DAEMON_UNAVAILABLE_HINT);
      return;
    }
    handleRecallDiagnostics(state, ctx, res);
    const recallText = typeof res.context === "string" ? res.context.trim() : "";
    const used = Array.isArray(res.usedMemories) ? res.usedMemories : [];
    state.lastRecallKey = recallKey;
    state.lastRecalled = used;
    state.lastRecallByWords = Boolean(res.byWords);
    if (recallText) {
      const memoryIds = used.map((m) => m?.id).filter((id): id is string => typeof id === "string" && id.length > 0);
      state.pinnedRecalls.set(pinKey, { content: recallText, timestamp: Date.now(), memoryIds });
    } else {
      state.pinnedRecalls.delete(pinKey);
    }
  } catch {
    if (state.sessionEpoch !== epoch) return;
    clearRecallState(state);
    notifyDegradedOnce(state, ctx, "daemon:unavailable", DAEMON_UNAVAILABLE_HINT);
  }
}

async function handleContextRecall(state: SessionState, event: Record<string, unknown>, ctx: ExtensionContextLike): Promise<unknown> {
  const messages = event?.messages as ContextMessageLike[] | undefined;
  if (!Array.isArray(messages) || messages.length === 0 || isStandby(state)) return undefined;

  const filtered = messages.filter((m) => m?.customType !== "tea-memory-recall");
  if (filtered.length === 0) return undefined;
  if (hasPendingToolTail(filtered)) return replayPinned(filtered, state.pinnedRecalls);

  const userTurn = findActiveUserTurn(filtered);
  if (!userTurn) return replayPinned(filtered, state.pinnedRecalls);

  const scope = resolveProjectScope(ctx?.cwd);
  const pinKey = turnPinKey(userTurn.idx, userTurn.msg, userTurn.text);
  const recallKey = `${scope.projectId}\0${scope.projectAliases.join("\0")}\0${pinKey}`;
  if (state.paused) {
    if (recallKey !== state.lastRecallKey) clearRecallState(state);
    return replayPinned(filtered, state.pinnedRecalls);
  }
  const epoch = state.sessionEpoch;
  if (recallKey !== state.lastRecallKey) {
    const excludeIds = collectRecentRecalledIds(filtered, userTurn.idx, state.pinnedRecalls, state.recallDedupTurns);
    await fetchAndPinRecall(state, ctx, userTurn.text, scope, excludeIds, pinKey, recallKey, epoch);
  }
  if (state.sessionEpoch !== epoch) return undefined;
  return replayPinned(filtered, state.pinnedRecalls);
}

function buildExtractMessages(rawMessages: ContextMessageLike[], tz: string) {
  // agent_end contains this run's new messages, including any follow-ups.
  // Tool-call text is progress, not an answer. The service owns the context budget.
  return rawMessages
    .filter((m) => m?.role === "user" || (m?.role === "assistant" && m.stopReason !== "toolUse" && !hasToolCall(m)))
    .map((m, idx) => ({
      role: m.role as string,
      id: `m-${m.timestamp ?? idx}`,
      content: extractText(m.content),
      sentAt: new Date(typeof m.timestamp === "number" ? m.timestamp : Date.now()).toISOString(),
      timeZone: tz,
    }))
    .filter((m) => m.content.length > 0);
}

function buildExtractBody(messages: ReturnType<typeof buildExtractMessages>, scope: ProjectScope, timeZone: string) {
  const body = {
    messages,
    projectId: scope.projectId,
    projectAliases: scope.projectAliases.length ? scope.projectAliases : undefined,
    agentId: "tea",
    timeZone,
    auto: true,
  };
  // Only reduce the payload for transport. Never clip the text of either message.
  if (messages.length <= 2 || Buffer.byteLength(JSON.stringify(body)) <= MAX_DAEMON_REQUEST_BYTES) return body;
  const answer = messages.findLastIndex((m) => m.role === "assistant");
  const user = messages.findLastIndex((m, i) => i < answer && m.role === "user");
  if (user >= 0) body.messages = [messages[user], messages[answer]];
  return body;
}

function handleExtractOutcome(state: SessionState, ctx: ExtensionContextLike, res: ExtractResponse | null): void {
  if (!res) {
    notifyDegradedOnce(state, ctx, "daemon:unavailable", DAEMON_UNAVAILABLE_HINT);
  } else if (res.skipped === "no LLM model configured") {
    notifySetupOnce(state, ctx, "extract:no-llm", "tea-memory: auto-extraction skipped (no LLM model configured). Run `tea-memory init` or `tea-memory doctor` to configure.");
  } else if (!res.skipped) {
    clearPersistedNotice(state.dataDir, "extract:no-llm");
  }
}

function handleAgentEndExtract(state: SessionState, event: Record<string, unknown>, ctx: ExtensionContextLike): void {
  if (state.paused || isStandby(state)) return;
  const rawMessages = event?.messages as ContextMessageLike[] | undefined;
  if (!Array.isArray(rawMessages) || rawMessages.length < 2) return;
  const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  const turnMsgs = buildExtractMessages(rawMessages, tz);
  if (turnMsgs.length < 2) return;

  const extractBody = buildExtractBody(turnMsgs, resolveProjectScope(ctx?.cwd), tz);
  const epoch = state.sessionEpoch;
  void callDaemon<ExtractResponse>(
    state, "POST", "/api/memories/extract", extractBody, EXTRACT_TIMEOUT_MS, notifyUpgradeFailed(state, ctx),
  ).then((res) => {
    if (state.sessionEpoch !== epoch) return;
    handleExtractOutcome(state, ctx, res);
  }).catch((err) => {
    if (state.sessionEpoch !== epoch) return;
    if (err instanceof DaemonRequestError && !err.reconnectable) {
      notifyDegradedOnce(state, ctx, "extract:failed", `tea-memory: auto-extraction failed (${err.message}). Run \`tea-memory doctor\` to inspect.`);
    } else {
      notifyDegradedOnce(state, ctx, "daemon:unavailable", DAEMON_UNAVAILABLE_HINT);
    }
  });
}

export function registerTeaMemoryExtension(pi: ExtensionAPILike, envOrOpts?: NodeJS.ProcessEnv | TeaMemoryExtensionOptions): void {
  const opts = normalizeExtensionOptions(envOrOpts);
  if (opts.enabled === false) return;
  const env = opts.env ?? process.env;
  const recallDedupTurns = typeof opts.recallDedupTurns === "number" && Number.isFinite(opts.recallDedupTurns)
    ? Math.max(0, Math.floor(opts.recallDedupTurns))
    : DEFAULT_RECALL_DEDUP_TURNS;
  const recallTimeoutMs = typeof opts.recallTimeoutMs === "number" && Number.isFinite(opts.recallTimeoutMs) && opts.recallTimeoutMs > 0
    ? Math.floor(opts.recallTimeoutMs)
    : undefined;
  const state: SessionState = {
    dataDir: opts.dataDir?.trim() || resolveDataDir(env),
    env,
    binPath: opts.binPath?.trim() || "",
    expectedVersion: opts.expectedVersion?.trim() || "",
    autoRestartOnVersionMismatch: opts.autoRestartOnVersionMismatch ?? true,
    standbyWhenUninitialized: opts.standbyWhenUninitialized ?? false,
    recallDedupTurns,
    recallTimeoutMs,
    paused: false,
    sessionEpoch: 0,
    upgradeAttempted: false,
    upgradeInFlight: null,
    lastRecallKey: "",
    lastRecalled: [],
    lastRecallByWords: false,
    pinnedRecalls: new Map<string, PinnedRecall>(),
    notifiedIssues: new Set<string>(),
  };
  const resetBranch = () => {
    state.sessionEpoch += 1;
    clearRecallState(state);
    state.pinnedRecalls.clear();
    state.notifiedIssues.clear();
    state.upgradeAttempted = false;
  };
  const resetSession = () => {
    resetBranch();
    state.paused = false;
  };

  pi.on("session_start", resetSession);
  pi.on("session_tree", resetBranch);
  pi.on("session_shutdown", resetSession);
  pi.on("context", (event, ctx) => handleContextRecall(state, event, ctx));
  pi.on("agent_end", (event, ctx) => handleAgentEndExtract(state, event, ctx));
  pi.registerCommand("memory", {
    description: "Inspect and manage tea-memory: /memory [search <q> | add <text> | list | last | pause | resume | status | sleep [status|preview|run] | doctor]",
    getArgumentCompletions: (prefix) => {
      if (prefix.includes(" ")) return null;
      const needle = prefix.trim().toLowerCase();
      const matched = MEMORY_SUBCOMMANDS.filter((c) => c.value.startsWith(needle));
      return matched.length > 0 ? matched : null;
    },
    handler: (args, ctx) => handleMemoryCommand(state, args, resolveProjectScope(ctx?.cwd), ctx, notifyUpgradeFailed(state, ctx)),
  });
}

export default registerTeaMemoryExtension;
