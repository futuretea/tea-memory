import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import "./tea-memory-extract.test.mjs";

import registerTeaMemoryExtension, {
  isOlderDaemonVersion,
  normalizeExtensionOptions,
  normalizeGitRemoteUrl,
  resolveDataDir,
  resolveProjectId,
  resolveProjectScope,
  resolveRecallTimeoutMs,
} from "./tea-memory-ext.ts";

function createFakePi() {
  const handlers = new Map();
  const commands = new Map();
  return {
    handlers,
    commands,
    pi: {
      on(event, fn) {
        handlers.set(event, fn);
      },
      registerCommand(name, opts) {
        commands.set(name, opts);
      },
    },
  };
}

test("tea extension recalls via context hook without touching before_agent_start, extracts on agent_end, and runs /memory", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-ext-"));
  const token = "test-loopback-bearer-token";
  const seenRequests = [];

  const server = http.createServer((req, res) => {
    const auth = req.headers["x-tea-memory-token"];
    if (auth !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const body = raw ? JSON.parse(raw) : null;
      seenRequests.push({ method: req.method, url: req.url, body });

      res.writeHead(200, { "Content-Type": "application/json" });
      if (req.url === "/api/memories/retrieve") {
        res.end(
          JSON.stringify({
            context: "## Relevant Memories\n1. User prefers Go CLIs",
            usedMemories: [{ id: "m1", content: "User prefers Go CLIs", score: 0.91 }],
          }),
        );
        return;
      }
      if (req.url === "/api/memories/extract") {
        res.end(JSON.stringify({ created: [], deleted: [] }));
        return;
      }
      if (req.url === "/api/memories/search") {
        res.end(
          JSON.stringify({
            results: [{ id: "m1", content: "User prefers Go CLIs", score: 0.91 }],
            byWords: false,
          }),
        );
        return;
      }
      if (req.url === "/api/memories/status") {
        res.end(JSON.stringify({ ready: true, activeEmbeddingModel: "local:all-MiniLM-L6-v2", needsRebuild: false }));
        return;
      }
      if (req.url === "/api/memories/stats") {
        res.end(JSON.stringify({ total: 3, withVectors: 3, archiveTotal: 1 }));
        return;
      }
      res.end(JSON.stringify({ ok: true }));
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const addr = `127.0.0.1:${address.port}`;
  fs.writeFileSync(path.join(tmpDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

  try {
    const { pi, handlers, commands } = createFakePi();
    registerTeaMemoryExtension(pi, { TEA_MEMORY_DATA_DIR: tmpDir });

    // Contract: MUST NOT hook before_agent_start to mutate systemPrompt.
    assert.equal(handlers.has("before_agent_start"), false);
    assert.equal(handlers.has("context"), true);
    assert.equal(handlers.has("agent_end"), true);
    assert.equal(commands.has("memory"), true);

    const ctxHandler = handlers.get("context");
    const out = await ctxHandler(
      { messages: [{ role: "user", content: "Which language do I like for CLIs?" }] },
      { cwd: tmpDir },
    );
    assert.ok(out && Array.isArray(out.messages));
    assert.equal(out.messages.length, 2);
    assert.equal(out.messages[1].customType, "tea-memory-recall");
    assert.equal(out.messages[1].display, false);
    assert.match(out.messages[1].content, /User prefers Go CLIs/);

    // Tool-call tail must be skipped without re-injecting.
    const skipped = await ctxHandler(
      {
        messages: [
          { role: "user", content: "hi" },
          { role: "assistant", content: [{ type: "toolCall", name: "bash" }] },
        ],
      },
      { cwd: tmpDir },
    );
    assert.equal(skipped, undefined);

    // /memory search and /memory status notifications.
    const notifications = [];
    const cmd = commands.get("memory");
    await cmd.handler("search Go CLI", {
      cwd: tmpDir,
      ui: { notify: (msg, level) => notifications.push({ msg, level }) },
    });
    assert.match(notifications[0].msg, /User prefers Go CLIs/);

    await cmd.handler("status", {
      cwd: tmpDir,
      ui: { notify: (msg, level) => notifications.push({ msg, level }) },
    });
    assert.match(notifications[1].msg, /ready=true total=3 vectors=3/);

    // agent_end fires background extraction.
    const endHandler = handlers.get("agent_end");
    endHandler(
      {
        messages: [
          { role: "user", content: "I prefer Go for CLI tools", timestamp: Date.now() - 1000 },
          { role: "assistant", content: "Noted!", timestamp: Date.now() },
        ],
      },
      { cwd: tmpDir },
    );
    await new Promise((r) => setTimeout(r, 150));

    const extractReq = seenRequests.find((r) => r.url === "/api/memories/extract");
    assert.ok(extractReq, "expected background POST /api/memories/extract");
    assert.equal(extractReq.body.agentId, "tea");
    assert.equal(extractReq.body.auto, true);
    assert.equal(extractReq.body.messages.length, 2);
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("tea extension honors TEA_MEMORY_HOME, recovers from stale daemon.json, and supports IPv6 [::1]", async () => {
  assert.equal(resolveDataDir({ TEA_MEMORY_HOME: "/custom/home", TEA_MEMORY_DATA_DIR: "/fallback" }), "/custom/home");
  assert.equal(resolveDataDir({ TEA_MEMORY_DATA_DIR: "/fallback" }), "/fallback");

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-v6-"));
  const freshToken = "fresh-v6-token";
  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== freshToken) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    if (req.url === "/api/memories/status") {
      res.end(JSON.stringify({ ready: true, activeEmbeddingModel: "local:all-MiniLM-L6-v2", needsRebuild: false }));
      return;
    }
    if (req.url === "/api/memories/stats") {
      res.end(JSON.stringify({ total: 1, withVectors: 1, archiveTotal: 0 }));
      return;
    }
    res.end(JSON.stringify({}));
  });

  await new Promise((resolve) => server.listen(0, "::1", resolve));
  const addrV6 = `[::1]:${server.address().port}`;

  // Write a STALE daemon.json (wrong token) first, and provide a tiny fake CLI script
  // that rotates daemon.json to the fresh IPv6 [::1] address + token when invoked.
  fs.writeFileSync(
    path.join(tmpDir, "daemon.json"),
    JSON.stringify({ pid: 999999, addr: addrV6, token: "stale-token" }),
    { mode: 0o600 },
  );
  const fakeBin = path.join(tmpDir, "fake-tea-memory.sh");
  fs.writeFileSync(
    fakeBin,
    `#!/bin/sh\nprintf '%s' '{"pid":1,"addr":"${addrV6}","token":"${freshToken}"}' > "${path.join(tmpDir, "daemon.json")}"\n`,
    { mode: 0o700 },
  );

  try {
    const { pi, commands } = createFakePi();
    registerTeaMemoryExtension(pi, { TEA_MEMORY_HOME: tmpDir, TEA_MEMORY_BIN: fakeBin });

    const notifications = [];
    await commands.get("memory").handler("status", {
      cwd: tmpDir,
      ui: { notify: (msg, level) => notifications.push({ msg, level }) },
    });
    assert.equal(notifications.length, 1);
    assert.match(notifications[0].msg, /ready=true total=1 vectors=1/);
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("tea extension /memory sleep run polls 202 with runs fallback, handles 409 & disconnect without respawn, and preview shows details", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-sleep-"));
  const token = "sleep-test-token";
  let statusCalls = 0;
  let mode = "poll-fallback"; // poll-fallback | conflict | disconnect | stuck | failed

  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    if (req.method === "POST" && req.url === "/api/memories/sleep/run") {
      if (mode === "conflict") {
        res.writeHead(409, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "sleep cycle already in progress", currentRunId: "run-other" }));
        return;
      }
      statusCalls = 0;
      res.writeHead(202, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ success: true, runId: "run-42", status: "running", run: { id: "run-42", status: "running" } }));
      return;
    }
    if (req.method === "GET" && req.url === "/api/memories/sleep/status") {
      statusCalls += 1;
      if (mode === "disconnect") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "unauthorized" }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      if (mode === "stuck") {
        res.end(JSON.stringify({ sleeping: false, currentRunId: "", lastRun: { id: "run-42", status: "running" } }));
        return;
      }
      if (mode === "failed") {
        res.end(JSON.stringify({ sleeping: false, currentRunId: "", lastRun: { id: "run-42", status: "failed", error: "llm quota exceeded" } }));
        return;
      }
      if (statusCalls === 1) {
        res.end(JSON.stringify({ sleeping: true, currentRunId: "run-42" }));
        return;
      }
      // Simulate lastRun superseded by a newer run so extension must fall back to /sleep/runs.
      res.end(JSON.stringify({ sleeping: false, currentRunId: "", lastRun: { id: "run-99", status: "completed" } }));
      return;
    }
    if (req.method === "GET" && req.url.startsWith("/api/memories/sleep/runs")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          runs: [
            { id: "run-99", status: "completed", archivedExact: 0, archivedExpired: 0, archivedSimilarity: 0, archivedLlm: 0 },
            { id: "run-42", status: "completed", archivedExact: 2, archivedExpired: 1, archivedSimilarity: 0, archivedLlm: 3 },
          ],
        }),
      );
      return;
    }
    if (req.method === "POST" && req.url === "/api/memories/sleep/preview") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          success: true,
          report: {
            examined: 8,
            archiveProposed: [
              { id: "a1", reason: "exact_dup", content: "Duplicate preference one" },
              { id: "a2", reason: "expired", content: "Expired task two" },
              { id: "a3", reason: "exact_dup", content: "Dup three" },
              { id: "a4", reason: "exact_dup", content: "Dup four" },
              { id: "a5", reason: "exact_dup", content: "Dup five" },
              { id: "a6", reason: "exact_dup", content: "Dup six hidden" },
            ],
            synthesisProposed: [
              { durability: "permanent", content: "Synthesized combined fact", sourceIds: ["s1", "s2"] },
            ],
          },
        }),
      );
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;
  fs.writeFileSync(path.join(tmpDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

  // Marker script to prove mid-poll disconnect does NOT respawn the daemon.
  const respawnMarker = path.join(tmpDir, "respawned");
  const fakeBin = path.join(tmpDir, "fake-bin.sh");
  fs.writeFileSync(fakeBin, `#!/bin/sh\ntouch "${respawnMarker}"\n`, { mode: 0o700 });

  try {
    const { pi, commands } = createFakePi();
    registerTeaMemoryExtension(pi, { TEA_MEMORY_HOME: tmpDir, TEA_MEMORY_BIN: fakeBin });
    const cmd = commands.get("memory");

    // 1. 202 + poll + /sleep/runs fallback.
    const notes = [];
    const ui = { notify: (msg, level) => notes.push({ msg, level }) };
    await cmd.handler("sleep run", { cwd: tmpDir, ui });
    assert.ok(notes.some((n) => /run-42 \[completed\].*exact=2 expired=1 sim=0 llm=3/.test(n.msg)), `unexpected notes: ${JSON.stringify(notes)}`);

    // 2. 409 Conflict notice.
    mode = "conflict";
    const notes409 = [];
    await cmd.handler("sleep run", { cwd: tmpDir, ui: { notify: (msg, level) => notes409.push({ msg, level }) } });
    assert.equal(notes409.length, 1);
    assert.equal(notes409[0].level, "warning");
    assert.match(notes409[0].msg, /already running/i);

    // 3. Mid-poll 401/disconnect MUST NOT respawn daemon.
    mode = "disconnect";
    const notesDisc = [];
    await cmd.handler("sleep run", { cwd: tmpDir, ui: { notify: (msg, level) => notesDisc.push({ msg, level }) } });
    assert.ok(notesDisc.some((n) => /stopped or restarted/i.test(n.msg)), `unexpected disconnect notes: ${JSON.stringify(notesDisc)}`);
    assert.equal(fs.existsSync(respawnMarker), false, "mid-poll disconnect must not respawn daemon");

    // 4. Preview shows concrete details (capped at 5 + remainder).
    const notesPrev = [];
    await cmd.handler("sleep preview", { cwd: tmpDir, ui: { notify: (msg, level) => notesPrev.push({ msg, level }) } });
    assert.equal(notesPrev.length, 1);
    assert.match(notesPrev[0].msg, /Duplicate preference one/);
    assert.match(notesPrev[0].msg, /and 1 more/);
    assert.match(notesPrev[0].msg, /Synthesized combined fact/);
    assert.doesNotMatch(notesPrev[0].msg, /Dup six hidden/);

    // 5. Stuck running row exits cleanly with warning after stuckChecks >= 2.
    mode = "stuck";
    const notesStuck = [];
    await cmd.handler("sleep run", { cwd: tmpDir, ui: { notify: (msg, level) => notesStuck.push({ msg, level }) } });
    assert.ok(
      notesStuck.some((n) => n.level === "warning" && /no longer active without a terminal status/i.test(n.msg)),
      `unexpected stuck notes: ${JSON.stringify(notesStuck)}`,
    );

    // 6. Failed sleep run surfaces error message at "error" notify level.
    mode = "failed";
    const notesFailed = [];
    await cmd.handler("sleep run", { cwd: tmpDir, ui: { notify: (msg, level) => notesFailed.push({ msg, level }) } });
    assert.ok(
      notesFailed.some((n) => n.level === "error" && /run-42 \[failed\].*llm quota exceeded/.test(n.msg)),
      `unexpected failed notes: ${JSON.stringify(notesFailed)}`,
    );
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("tea extension stays silent on healthy turns and warns at most once per session on degradation", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-degrade-"));
  const token = "degrade-test-token";
  let scenario = "healthy"; // healthy | backfill | dim-mismatch | no-llm | disabled | extract-500

  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    if (req.url === "/api/memories/retrieve") {
      res.writeHead(200, { "Content-Type": "application/json" });
      if (scenario === "backfill") {
        res.end(JSON.stringify({ context: "", usedMemories: [], warning: "vectors are being backfilled in the background" }));
        return;
      }
      if (scenario === "dim-mismatch") {
        res.end(
          JSON.stringify({
            context: "## Relevant Memories\n1. Fallback lexical hit",
            usedMemories: [{ id: "m1", content: "Fallback lexical hit", score: 0.7 }],
            byWords: true,
            warning: "embedding dimension mismatch: query=384 stored=768 (run `tea-memory rebuild`)",
          }),
        );
        return;
      }
      res.end(JSON.stringify({ context: "## Relevant Memories\n1. Healthy hit", usedMemories: [{ id: "m1", content: "Healthy hit", score: 0.9 }] }));
      return;
    }
    if (req.url === "/api/memories/extract") {
      if (scenario === "extract-500") {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "upstream 429 rate limit" }));
        return;
      }
      if (scenario === "extract-400") {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "bad extract payload" }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      if (scenario === "no-llm") {
        res.end(JSON.stringify({ created: [], deleted: [], skipped: "no LLM model configured" }));
        return;
      }
      if (scenario === "disabled") {
        res.end(JSON.stringify({ created: [], deleted: [], skipped: "memory auto-summarize disabled" }));
        return;
      }
      res.end(JSON.stringify({ created: [], deleted: [] }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;
  fs.writeFileSync(path.join(tmpDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

  try {
    const { pi, handlers } = createFakePi();
    registerTeaMemoryExtension(pi, { TEA_MEMORY_HOME: tmpDir });
    const ctxHandler = handlers.get("context");
    const endHandler = handlers.get("agent_end");
    const sessionStart = handlers.get("session_start");

    const notes = [];
    const extCtx = { cwd: tmpDir, ui: { notify: (msg, level) => notes.push({ msg, level }) } };
    const turnMsgs = [
      { role: "user", content: "Hello", timestamp: 1 },
      { role: "assistant", content: "Hi", timestamp: 2 },
    ];

    // 1. Healthy recall + extract -> 0 notifications.
    await ctxHandler({ messages: [{ role: "user", content: "Turn 1" }] }, extCtx);
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 0, `expected silent healthy turn, got ${JSON.stringify(notes)}`);

    // 2. Transient background backfill & intentionally disabled auto-summarize -> 0 notifications.
    scenario = "backfill";
    await ctxHandler({ messages: [{ role: "user", content: "Turn 2" }] }, extCtx);
    scenario = "disabled";
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 0, `expected silent backfill/disabled, got ${JSON.stringify(notes)}`);

    // 3. Dimension mismatch recall warns ONCE across repeated turns while still injecting lexical fallback.
    scenario = "dim-mismatch";
    const r1 = await ctxHandler({ messages: [{ role: "user", content: "Turn 3" }] }, extCtx);
    const r2 = await ctxHandler({ messages: [{ role: "user", content: "Turn 4" }] }, extCtx);
    assert.match(r1.messages[1].content, /Fallback lexical hit/);
    assert.match(r2.messages[1].content, /Fallback lexical hit/);
    assert.equal(notes.length, 1);
    assert.equal(notes[0].level, "warning");
    assert.match(notes[0].msg, /dimension mismatch.*tea-memory doctor/);

    // 4. Unconfigured LLM is a setup notice: warns ONCE across sessions (persisted in .ext-notices.json),
    // clears automatically on healthy extraction, and re-arms if later unconfigured again.
    scenario = "no-llm";
    endHandler({ messages: turnMsgs }, extCtx);
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(notes.length, 2);
    assert.match(notes[1].msg, /no LLM model configured.*tea-memory init/);

    sessionStart({}, extCtx);
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 2, "persisted setup notice must not nag again on a new session");

    // Healthy extraction clears persisted setup notice so a future regression re-arms it.
    scenario = "healthy";
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    sessionStart({}, extCtx);
    scenario = "no-llm";
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 3, "expected setup notice to re-arm after healthy recovery cleared it");

    // 5. Extract non-reconnectable failures (HTTP 500 or 4xx/timeout) warn as extract:failed once per session.
    scenario = "extract-500";
    endHandler({ messages: turnMsgs }, extCtx);
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(notes.length, 4);
    assert.match(notes[3].msg, /auto-extraction failed.*429/);

    sessionStart({}, extCtx);
    scenario = "extract-400";
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 5);
    assert.match(notes[4].msg, /auto-extraction failed.*bad extract payload/);
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  // 6. Daemon completely unavailable (missing binary, no daemon.json) warns ONCE across both context and agent_end.
  const emptyDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-offline-"));
  try {
    const { pi, handlers } = createFakePi();
    registerTeaMemoryExtension(pi, { TEA_MEMORY_HOME: emptyDir, TEA_MEMORY_BIN: path.join(emptyDir, "nonexistent-bin") });
    const offlineNotes = [];
    const extCtx = { cwd: emptyDir, ui: { notify: (msg, level) => offlineNotes.push({ msg, level }) } };

    const out = await handlers.get("context")({ messages: [{ role: "user", content: "Offline turn" }] }, extCtx);
    assert.equal(out, undefined);
    handlers.get("agent_end")(
      {
        messages: [
          { role: "user", content: "Offline turn", timestamp: 1 },
          { role: "assistant", content: "Reply", timestamp: 2 },
        ],
      },
      extCtx,
    );
    await new Promise((r) => setTimeout(r, 120));
    assert.equal(offlineNotes.length, 1, `expected single deduplicated offline notice, got ${JSON.stringify(offlineNotes)}`);
    assert.equal(offlineNotes[0].level, "warning");
    assert.match(offlineNotes[0].msg, /daemon is unavailable.*tea-memory doctor/);
  } finally {
    fs.rmSync(emptyDir, { recursive: true, force: true });
  }
});

test("resolveProjectId consolidates linked git worktrees to main repo while preserving regular repos and submodules", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-wt-"));
  try {
    // 1. Regular git repo + nested directory.
    const mainRepo = path.join(root, "alpha-app");
    fs.mkdirSync(path.join(mainRepo, ".git", "worktrees", "feat-abs"), { recursive: true });
    fs.mkdirSync(path.join(mainRepo, ".git", "worktrees", "feat-rel"), { recursive: true });
    fs.mkdirSync(path.join(mainRepo, "src", "nested"), { recursive: true });
    assert.equal(resolveProjectId(mainRepo), "alpha-app");
    assert.equal(resolveProjectId(path.join(mainRepo, "src", "nested")), "alpha-app");

    // 2. Linked worktree with absolute gitdir + commondir -> main repo name.
    const absWt = path.join(root, "alpha-app-feat-abs");
    fs.mkdirSync(path.join(absWt, "pkg"), { recursive: true });
    fs.writeFileSync(path.join(absWt, ".git"), `gitdir: ${path.join(mainRepo, ".git", "worktrees", "feat-abs")}\n`);
    fs.writeFileSync(path.join(mainRepo, ".git", "worktrees", "feat-abs", "commondir"), "../..\n");
    assert.equal(resolveProjectId(absWt), "alpha-app");
    assert.equal(resolveProjectId(path.join(absWt, "pkg")), "alpha-app");

    // 3. Linked worktree with relative gitdir + commondir -> main repo name.
    const relWt = path.join(root, "alpha-app-feat-rel");
    fs.mkdirSync(relWt, { recursive: true });
    fs.writeFileSync(path.join(relWt, ".git"), "gitdir: ../alpha-app/.git/worktrees/feat-rel\n");
    fs.writeFileSync(path.join(mainRepo, ".git", "worktrees", "feat-rel", "commondir"), "../..\n");
    assert.equal(resolveProjectId(relWt), "alpha-app");

    // 4. Bare repo linked worktree (<repo>.git) -> strips .git suffix.
    const bareRepo = path.join(root, "beta-core.git");
    fs.mkdirSync(path.join(bareRepo, "worktrees", "wt1"), { recursive: true });
    fs.writeFileSync(path.join(bareRepo, "worktrees", "wt1", "commondir"), "../..\n");
    const bareWt = path.join(root, "wt-beta-1");
    fs.mkdirSync(bareWt, { recursive: true });
    fs.writeFileSync(path.join(bareWt, ".git"), `gitdir: ${path.join(bareRepo, "worktrees", "wt1")}\n`);
    assert.equal(resolveProjectId(bareWt), "beta-core");

    // 5. Submodule (.git file with gitdir, NO commondir) -> keeps submodule directory basename.
    const subMod = path.join(mainRepo, "deps", "sub-lib");
    fs.mkdirSync(path.join(mainRepo, ".git", "modules", "deps", "sub-lib"), { recursive: true });
    fs.mkdirSync(subMod, { recursive: true });
    fs.writeFileSync(path.join(subMod, ".git"), "gitdir: ../../.git/modules/deps/sub-lib\n");
    assert.equal(resolveProjectId(subMod), "sub-lib");

    // 6. Malformed .git file falls back cleanly to directory basename.
    const broken = path.join(root, "broken-git");
    fs.mkdirSync(broken, { recursive: true });
    fs.writeFileSync(path.join(broken, ".git"), "not a valid gitdir pointer\n");
    assert.equal(resolveProjectId(broken), "broken-git");
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("tea extension /memory last inspects previous turn recalls, clears on empty/reset, and /memory status shows extractHealth", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-last-"));
  const token = "last-test-token";
  let returnHits = true;

  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    if (req.url === "/api/memories/retrieve") {
      if (returnHits) {
        res.end(
          JSON.stringify({
            context: "## Relevant Memories\n1. Use Go 1.26",
            usedMemories: [
              { id: "m-101", content: "Use Go 1.26 with zero CGO", score: 0.88 },
              { id: "m-102", content: "Prefer concise CLI output", score: 0.74 },
            ],
            byWords: true,
          }),
        );
      } else {
        res.end(JSON.stringify({ context: "", usedMemories: [], byWords: false }));
      }
      return;
    }
    if (req.url === "/api/memories/status") {
      res.end(
        JSON.stringify({
          ready: true,
          activeEmbeddingModel: "local:multilingual-e5-small",
          needsRebuild: false,
          extractHealth: { model: "openai:gpt-4o-mini", consecutiveErrors: 2, lastError: "upstream 429" },
        }),
      );
      return;
    }
    if (req.url === "/api/memories/stats") {
      res.end(JSON.stringify({ total: 4, withVectors: 4, archiveTotal: 0 }));
      return;
    }
    res.end(JSON.stringify({}));
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;
  fs.writeFileSync(path.join(tmpDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

  try {
    const { pi, handlers, commands } = createFakePi();
    registerTeaMemoryExtension(pi, { TEA_MEMORY_HOME: tmpDir });
    const cmd = commands.get("memory");
    const ctxHandler = handlers.get("context");
    const sessionStart = handlers.get("session_start");

    // Completion includes "last".
    const completions = cmd.getArgumentCompletions("l") ?? [];
    assert.ok(completions.some((c) => c.value === "last"), `expected 'last' completion in ${JSON.stringify(completions)}`);

    const runCmd = async (arg) => {
      const notes = [];
      await cmd.handler(arg, { cwd: tmpDir, ui: { notify: (msg, level) => notes.push({ msg, level }) } });
      return notes;
    };

    // 1. Before any turn -> empty notice.
    let notes = await runCmd("last");
    assert.match(notes[0].msg, /No memories were recalled on the last turn/);

    // 2. After recall -> lists IDs, scores, mode, and delete hint.
    await ctxHandler({ messages: [{ role: "user", content: "Which Go version?" }] }, { cwd: tmpDir });
    notes = await runCmd("last");
    assert.match(notes[0].msg, /Last turn recalled 2 \(words\)/);
    assert.match(notes[0].msg, /\[0\.88\] \(m-101\) Use Go 1\.26 with zero CGO/);
    assert.match(notes[0].msg, /\[0\.74\] \(m-102\) Prefer concise CLI output/);
    assert.match(notes[0].msg, /tea-memory delete <id>/);

    // 3. Subsequent turn with 0 recalled memories clears previous list.
    returnHits = false;
    await ctxHandler({ messages: [{ role: "user", content: "Unrelated turn" }] }, { cwd: tmpDir });
    notes = await runCmd("last");
    assert.match(notes[0].msg, /No memories were recalled on the last turn/);

    // 4. Recall then session_start clears lastRecalled.
    returnHits = true;
    await ctxHandler({ messages: [{ role: "user", content: "Another Go turn" }] }, { cwd: tmpDir });
    sessionStart({}, { cwd: tmpDir });
    notes = await runCmd("last");
    assert.match(notes[0].msg, /No memories were recalled on the last turn/);

    // 5. /memory status surfaces extractHealth warning count and message.
    notes = await runCmd("status");
    assert.match(notes[0].msg, /extractWarn=2 \(upstream 429\)/);
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("tea extension loads cleanly through a single-file symlink into an external extensions directory", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-symlink-"));
  const linkPath = path.join(tmpDir, "tea-memory.ts");
  const targetPath = path.resolve(import.meta.dirname, "tea-memory-ext.ts");
  fs.symlinkSync(targetPath, linkPath);

  const token = "symlink-test-token";
  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    if (req.url === "/api/memories/status") {
      res.end(JSON.stringify({ ready: true, activeEmbeddingModel: "local:all-MiniLM-L6-v2", needsRebuild: false }));
      return;
    }
    if (req.url === "/api/memories/stats") {
      res.end(JSON.stringify({ total: 2, withVectors: 2, archiveTotal: 0 }));
      return;
    }
    res.end(JSON.stringify({}));
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;
  fs.writeFileSync(path.join(tmpDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

  try {
    const mod = await import(`${pathToFileURL(linkPath).href}?t=${Date.now()}`);
    assert.equal(typeof mod.default, "function");
    assert.equal(typeof mod.registerTeaMemoryExtension, "function");
    assert.equal(typeof mod.resolveDataDir, "function");
    assert.equal(typeof mod.resolveProjectId, "function");
    assert.equal(typeof mod.extractText, "function");

    const { pi, commands } = createFakePi();
    mod.default(pi, { TEA_MEMORY_HOME: tmpDir });
    const notes = [];
    await commands.get("memory").handler("status", {
      cwd: tmpDir,
      ui: { notify: (msg, level) => notes.push({ msg, level }) },
    });
    assert.equal(notes.length, 1);
    assert.match(notes[0].msg, /ready=true total=2 vectors=2/);
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("tea extension options support enabled=false, explicit binPath/dataDir, and once-per-session smooth upgrade restart without downgrading newer daemons", async () => {
  // 1. Semver comparison rules.
  assert.equal(isOlderDaemonVersion("0.1.0", "0.2.0"), true);
  assert.equal(isOlderDaemonVersion(undefined, "0.2.0"), true);
  assert.equal(isOlderDaemonVersion("0.2.0-rc.1", "0.2.0"), true);
  assert.equal(isOlderDaemonVersion("0.2.0", "0.2.0"), false);
  assert.equal(isOlderDaemonVersion("0.3.0", "0.2.0"), false);
  assert.equal(isOlderDaemonVersion("0.1.0", "0.2.0-dev"), false);
  assert.equal(isOlderDaemonVersion("0.2.0-dev", "0.2.0"), false);

  // 2. enabled=false registers nothing.
  const disabledPi = createFakePi();
  registerTeaMemoryExtension(disabledPi.pi, { enabled: false });
  assert.equal(disabledPi.handlers.size, 0);
  assert.equal(disabledPi.commands.size, 0);

  // 3. Older daemon triggers one smooth `daemon restart`, rotates token/version, and serves the turn silently.
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-upgrade-"));
  const oldToken = "old-v010-token";
  const newToken = "new-v020-token";
  const seenTokens = [];
  const server = http.createServer((req, res) => {
    const got = req.headers["x-tea-memory-token"];
    seenTokens.push(got);
    if (got !== newToken && got !== oldToken) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    if (req.url === "/api/memories/retrieve") {
      res.end(JSON.stringify({ context: "## Relevant Memories\n1. Upgraded hit", usedMemories: [{ id: "m1", content: "Upgraded hit", score: 0.9 }] }));
      return;
    }
    res.end(JSON.stringify({}));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;

  const restartCallsFile = path.join(tmpDir, "restart-calls.log");
  const fakeBin = path.join(tmpDir, "fake-tea-memory.sh");
  fs.writeFileSync(
    fakeBin,
    `#!/bin/sh
printf '%s\\n' "$*" >> "${restartCallsFile}"
if [ "$3" = "daemon" ] && [ "$4" = "restart" ]; then
  printf '%s' '{"pid":2,"addr":"${addr}","token":"${newToken}","version":"0.2.0"}' > "${path.join(tmpDir, "daemon.json")}"
  printf '%s\\n' '{"restarted":true,"version":"0.2.0"}'
  exit 0
fi
exit 1
`,
    { mode: 0o700 },
  );

  try {
    fs.writeFileSync(
      path.join(tmpDir, "daemon.json"),
      JSON.stringify({ pid: 1, addr, token: oldToken, version: "0.1.0" }),
      { mode: 0o600 },
    );

    const { pi, handlers } = createFakePi();
    registerTeaMemoryExtension(pi, {
      env: {},
      dataDir: tmpDir,
      binPath: fakeBin,
      expectedVersion: "0.2.0",
    });

    const notes = [];
    const extCtx = { cwd: tmpDir, ui: { notify: (msg, level) => notes.push({ msg, level }) } };
    const out = await handlers.get("context")({ messages: [{ role: "user", content: "Turn 1" }] }, extCtx);
    assert.match(out.messages[1].content, /Upgraded hit/);
    assert.equal(notes.length, 0, `expected silent smooth upgrade, got ${JSON.stringify(notes)}`);
    assert.equal(seenTokens[0], newToken, "request should run against upgraded daemon token");
    const calls = fs.readFileSync(restartCallsFile, "utf8").trim().split("\n");
    assert.equal(calls.length, 1);
    assert.match(calls[0], /--data-dir .* daemon restart --json/);

    // 4. Newer daemon (0.3.0 > 0.2.0) must NOT trigger any restart/downgrade.
    fs.writeFileSync(
      path.join(tmpDir, "daemon.json"),
      JSON.stringify({ pid: 3, addr, token: newToken, version: "0.3.0" }),
      { mode: 0o600 },
    );
    handlers.get("session_start")({}, extCtx);
    await handlers.get("context")({ messages: [{ role: "user", content: "Turn 2" }] }, extCtx);
    assert.equal(fs.readFileSync(restartCallsFile, "utf8").trim().split("\n").length, 1, "newer daemon must not be downgraded");

    // 5. Failing restart degrades cleanly with one warning and still falls back to reachable daemon.
    const failBin = path.join(tmpDir, "fail-tea-memory.sh");
    fs.writeFileSync(failBin, "#!/bin/sh\nexit 1\n", { mode: 0o700 });
    fs.writeFileSync(
      path.join(tmpDir, "daemon.json"),
      JSON.stringify({ pid: 1, addr, token: oldToken, version: "0.1.0" }),
      { mode: 0o600 },
    );
    const failPi = createFakePi();
    registerTeaMemoryExtension(failPi.pi, {
      env: {},
      dataDir: tmpDir,
      binPath: failBin,
      expectedVersion: "v0.2.0",
    });
    const failNotes = [];
    const failCtx = { cwd: tmpDir, ui: { notify: (msg, level) => failNotes.push({ msg, level }) } };
    const out1 = await failPi.handlers.get("context")({ messages: [{ role: "user", content: "Turn A" }] }, failCtx);
    const out2 = await failPi.handlers.get("context")({ messages: [{ role: "user", content: "Turn B" }] }, failCtx);
    assert.match(out1.messages[1].content, /Upgraded hit/);
    assert.match(out2.messages[1].content, /Upgraded hit/);
    assert.equal(failNotes.length, 1, `expected deduplicated once-per-session upgrade warning, got ${JSON.stringify(failNotes)}`);
    assert.equal(failNotes[0].level, "warning");
    assert.match(failNotes[0].msg, /automatic daemon restart to v0\.2\.0 failed.*tea-memory daemon restart/);
    assert.doesNotMatch(failNotes[0].msg, /vv0\.2\.0/);

    // 6. autoRestartOnVersionMismatch: false suppresses upgrade restart.
    const callsBeforeDisabled = fs.readFileSync(restartCallsFile, "utf8").trim().split("\n").length;
    fs.writeFileSync(
      path.join(tmpDir, "daemon.json"),
      JSON.stringify({ pid: 1, addr, token: oldToken, version: "0.1.0" }),
      { mode: 0o600 },
    );
    const noAutoPi = createFakePi();
    registerTeaMemoryExtension(noAutoPi.pi, {
      env: {},
      dataDir: tmpDir,
      binPath: fakeBin,
      expectedVersion: "0.2.0",
      autoRestartOnVersionMismatch: false,
    });
    await noAutoPi.handlers.get("context")({ messages: [{ role: "user", content: "No auto" }] }, extCtx);
    assert.equal(fs.readFileSync(restartCallsFile, "utf8").trim().split("\n").length, callsBeforeDisabled);

    // 7. Missing meta.version triggers upgrade and concurrent calls coalesce into one daemon restart.
    const slowRestartCalls = path.join(tmpDir, "coalesce-calls.log");
    const slowBin = path.join(tmpDir, "slow-tea-memory.sh");
    fs.writeFileSync(
      slowBin,
      `#!/bin/sh
printf '%s\\n' "$*" >> "${slowRestartCalls}"
sleep 0.15
printf '%s' '{"pid":4,"addr":"${addr}","token":"${newToken}","version":"0.2.0"}' > "${path.join(tmpDir, "daemon.json")}"
printf '%s\\n' '{"restarted":true,"version":"0.2.0"}'
`,
      { mode: 0o700 },
    );
    fs.writeFileSync(
      path.join(tmpDir, "daemon.json"),
      JSON.stringify({ pid: 1, addr, token: oldToken }),
      { mode: 0o600 },
    );
    const coalPi = createFakePi();
    registerTeaMemoryExtension(coalPi.pi, {
      env: {},
      dataDir: tmpDir,
      binPath: slowBin,
      expectedVersion: "0.2.0",
    });
    await Promise.all([
      coalPi.handlers.get("context")({ messages: [{ role: "user", content: "Concurrent A" }] }, extCtx),
      coalPi.commands.get("memory").handler("status", extCtx),
    ]);
    assert.equal(fs.readFileSync(slowRestartCalls, "utf8").trim().split("\n").length, 1, "concurrent upgrade calls must coalesce into one restart");

    // 8. normalizeExtensionOptions ignores ambient process.env.binPath/dataDir and preserves process.env on {} / { env: undefined }.
    const savedBinPath = process.env.binPath;
    const savedHome = process.env.TEA_MEMORY_HOME;
    process.env.binPath = "/ambient/evil-bin";
    process.env.TEA_MEMORY_HOME = "/ambient/home";
    try {
      const fromDefault = normalizeExtensionOptions();
      assert.equal(fromDefault.binPath, undefined);
      assert.equal(fromDefault.env, process.env);

      const fromProcessEnv = normalizeExtensionOptions(process.env);
      assert.equal(fromProcessEnv.binPath, undefined);
      assert.equal(fromProcessEnv.env, process.env);

      const fromEmpty = normalizeExtensionOptions({});
      assert.equal(fromEmpty.env, process.env);
      assert.equal(resolveDataDir(fromEmpty.env), "/ambient/home");

      const fromUndefinedEnv = normalizeExtensionOptions({ env: undefined, dataDir: "/explicit/dir" });
      assert.equal(fromUndefinedEnv.dataDir, "/explicit/dir");
      assert.equal(fromUndefinedEnv.env, process.env);
    } finally {
      if (savedBinPath === undefined) delete process.env.binPath;
      else process.env.binPath = savedBinPath;
      if (savedHome === undefined) delete process.env.TEA_MEMORY_HOME;
      else process.env.TEA_MEMORY_HOME = savedHome;
    }
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("tea extension supports standbyWhenUninitialized, /memory pause|resume, and in-place multi-turn recall pinning", async () => {
  // 1. standbyWhenUninitialized stays completely silent without spawning when dataDir has no state.
  const emptyDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-standby-"));
  const spawnMarker = path.join(emptyDir, "spawned");
  const fakeBin = path.join(emptyDir, "fake-bin.sh");
  fs.writeFileSync(fakeBin, `#!/bin/sh\ntouch "${spawnMarker}"\nexit 1\n`, { mode: 0o700 });

  const token = "pin-test-token";
  let retrieveCalls = 0;
  let extractCalls = 0;
  let noModel = true;
  let emptyNextRetrieve = false;
  let retrieveDelayMs = 0;
  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = chunks.length > 0 ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {};
      const respond = (payload) => {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(payload));
      };
      if (req.url === "/api/memories/retrieve") {
        retrieveCalls += 1;
        const payload =
          emptyNextRetrieve || body.message === "Turn 3 empty"
            ? { context: "", usedMemories: [], byWords: false }
            : {
                context: `## Relevant Memories\n1. Recall for ${body.message}`,
                usedMemories: [{ id: `m-${retrieveCalls}`, content: `Recall for ${body.message}`, score: 0.9 }],
                byWords: noModel,
                noEmbeddingModel: noModel,
                warning: noModel ? "local embedding model is not downloaded" : "",
              };
        emptyNextRetrieve = false;
        if (retrieveDelayMs > 0) {
          const delay = retrieveDelayMs;
          retrieveDelayMs = 0;
          setTimeout(() => respond(payload), delay);
          return;
        }
        respond(payload);
        return;
      }
      if (req.url === "/api/memories/extract") {
        extractCalls += 1;
        respond({ created: [], deleted: [] });
        return;
      }
      if (req.url === "/api/memories/status") {
        respond({ ready: true, activeEmbeddingModel: "local:multilingual-e5-small", needsRebuild: false });
        return;
      }
      if (req.url === "/api/memories/stats") {
        respond({ total: 2, withVectors: 2, archiveTotal: 0 });
        return;
      }
      respond({});
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;

  try {
    const { pi, handlers, commands } = createFakePi();
    registerTeaMemoryExtension(pi, { env: {}, dataDir: emptyDir, binPath: fakeBin, standbyWhenUninitialized: true });
    const ctxHandler = handlers.get("context");
    const endHandler = handlers.get("agent_end");
    const sessionStart = handlers.get("session_start");
    const sessionTree = handlers.get("session_tree");
    const cmd = commands.get("memory");

    const notes = [];
    const extCtx = { cwd: emptyDir, ui: { notify: (msg, level) => notes.push({ msg, level }) } };

    assert.equal(await ctxHandler({ messages: [{ role: "user", content: "Hello" }] }, extCtx), undefined);
    endHandler({ messages: [{ role: "user", content: "Hello", timestamp: 1 }, { role: "assistant", content: "Hi", timestamp: 2 }] }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 0, `standby must emit zero notices, got ${JSON.stringify(notes)}`);
    assert.equal(fs.existsSync(spawnMarker), false, "standby must not spawn daemon");

    for (const subCmd of ["status", "list", "search foo", "sleep status"]) {
      const nBefore = notes.length;
      await cmd.handler(subCmd, extCtx);
      assert.equal(notes.length, nBefore + 1);
      assert.equal(notes[notes.length - 1].level, "info");
      assert.match(notes[notes.length - 1].msg, /in standby.*tea-memory init/);
      assert.equal(fs.existsSync(spawnMarker), false, `standby /memory ${subCmd} must not spawn daemon`);
    }

    // 2. Activating (creating daemon.json) immediately enables recall, in-place turn pinning, and once-ever no-model notice.
    fs.writeFileSync(path.join(emptyDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });
    const u1 = { role: "user", content: "Turn 1", timestamp: 100 };
    const t1 = await ctxHandler({ messages: [u1] }, extCtx);
    assert.equal(t1.messages.length, 2);
    assert.equal(t1.messages[1].customType, "tea-memory-recall");
    assert.match(t1.messages[1].content, /Recall for Turn 1/);
    const r1Timestamp = t1.messages[1].timestamp;
    assert.equal(retrieveCalls, 1);

    // Tool-call continuation replays pinned R1 in-place right after U1 without calling daemon again.
    const a1Tool = { role: "assistant", content: [{ type: "toolCall", name: "bash" }] };
    const t1Res = { role: "toolResult", content: "ok" };
    const t1Cont = await ctxHandler({ messages: [u1, a1Tool, t1Res] }, extCtx);
    assert.equal(retrieveCalls, 1, "tool-call continuation must not re-query daemon");
    assert.equal(t1Cont.messages.length, 4);
    assert.equal(t1Cont.messages[1].customType, "tea-memory-recall");
    assert.equal(t1Cont.messages[1].timestamp, r1Timestamp, "pinned recall timestamp must stay byte-identical");
    assert.equal(t1Cont.messages[2], a1Tool);

    // Turn 2 replays pinned R1 after U1 AND pins R2 after U2 (preserving prefix [U1, R1, A1]).
    noModel = false;
    const a1Final = { role: "assistant", content: "Done 1" };
    const u2 = { role: "user", content: "Turn 2", timestamp: 200 };
    const t2 = await ctxHandler({ messages: [u1, a1Final, u2] }, extCtx);
    assert.equal(retrieveCalls, 2);
    assert.equal(t2.messages.length, 5);
    assert.equal(t2.messages[0], u1);
    assert.equal(t2.messages[1].customType, "tea-memory-recall");
    assert.match(t2.messages[1].content, /Recall for Turn 1/);
    assert.equal(t2.messages[1].timestamp, r1Timestamp);
    assert.equal(t2.messages[2], a1Final);
    assert.equal(t2.messages[3], u2);
    assert.equal(t2.messages[4].customType, "tea-memory-recall");
    assert.match(t2.messages[4].content, /Recall for Turn 2/);

    // Turn 3 returns empty recall -> prior pinned recalls R1 and R2 still stay in place, /memory last is empty.
    const a2Final = { role: "assistant", content: "Done 2" };
    const u3 = { role: "user", content: "Turn 3 empty", timestamp: 300 };
    const t3 = await ctxHandler({ messages: [u1, a1Final, u2, a2Final, u3] }, extCtx);
    assert.equal(t3.messages.length, 7);
    assert.equal(t3.messages[6], u3);
    const lastNotes = [];
    await cmd.handler("last", { cwd: emptyDir, ui: { notify: (msg, level) => lastNotes.push({ msg, level }) } });
    assert.match(lastNotes[0].msg, /No memories were recalled on the last turn/);

    // 3. /memory pause skips new recall & extraction, clears stale /memory last once a paused turn runs,
    // survives in-session session_tree branch navigation, and /memory resume restores.
    const u3b = { role: "user", content: "Turn 3b recalled", timestamp: 350 };
    await ctxHandler({ messages: [u1, a1Final, u2, a2Final, u3, { role: "assistant", content: "Done 3" }, u3b] }, extCtx);
    const pauseNotes = [];
    await cmd.handler("pause", { cwd: emptyDir, ui: { notify: (msg, level) => pauseNotes.push({ msg, level }) } });
    assert.match(pauseNotes[0].msg, /paused for this session/);
    const statusPaused = [];
    await cmd.handler("status", { cwd: emptyDir, ui: { notify: (msg, level) => statusPaused.push({ msg, level }) } });
    assert.match(statusPaused[0].msg, /paused=true/);

    // Before a paused turn runs, /memory last still reflects Turn 3b.
    const lastBeforePausedTurn = [];
    await cmd.handler("last", { cwd: emptyDir, ui: { notify: (msg, level) => lastBeforePausedTurn.push({ msg, level }) } });
    assert.match(lastBeforePausedTurn[0].msg, /Recall for Turn 3b recalled/);

    const a3bFinal = { role: "assistant", content: "Done 3b" };
    const u4 = { role: "user", content: "Turn 4 paused", timestamp: 400 };
    const callsBeforePause = retrieveCalls;
    const t4 = await ctxHandler({ messages: [u1, a1Final, u2, a2Final, u3, { role: "assistant", content: "Done 3" }, u3b, a3bFinal, u4] }, extCtx);
    assert.equal(retrieveCalls, callsBeforePause, "paused session must not query daemon for new turns");
    assert.equal(t4.messages.length, 12, "earlier pinned recalls R1, R2, R3b stay intact while Turn 4 gets none");
    const lastAfterPausedTurn = [];
    await cmd.handler("last", { cwd: emptyDir, ui: { notify: (msg, level) => lastAfterPausedTurn.push({ msg, level }) } });
    assert.match(lastAfterPausedTurn[0].msg, /No memories were recalled on the last turn/, "paused turn must clear stale /memory last");

    // Image-only follow-up user turn after a paused/answered turn must preserve earlier pins without retroactively recalling u4.
    const a4Final = { role: "assistant", content: "Reply 4", timestamp: 401 };
    endHandler({ messages: [u4, a4Final] }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(extractCalls, 0, "paused session must skip extraction");

    const resumeNotes = [];
    await cmd.handler("resume", { cwd: emptyDir, ui: { notify: (msg, level) => resumeNotes.push({ msg, level }) } });
    assert.match(resumeNotes[0].msg, /resumed for this session/);
    const u5Image = { role: "user", content: [{ type: "image", data: "abc" }], timestamp: 450 };
    const callsBeforeImage = retrieveCalls;
    const t5Img = await ctxHandler({ messages: [u1, a1Final, u2, a2Final, u3, { role: "assistant", content: "Done 3" }, u3b, a3bFinal, u4, a4Final, u5Image] }, extCtx);
    assert.equal(retrieveCalls, callsBeforeImage, "image-only user turn must not scan back and retroactively recall u4");
    assert.equal(t5Img.messages.length, 14, "earlier pinned recalls R1, R2, R3b must still be preserved on image-only turn");

    // Re-query returning empty (e.g. after switching project/cwd) must clear any stale pin at pinKey.
    emptyNextRetrieve = true;
    const tRequery = await ctxHandler({ messages: [u1] }, { cwd: path.join(emptyDir, "other-project") });
    assert.equal(tRequery, undefined, "empty re-query must clear stale pin at pinKey");

    // session_tree branch navigation keeps /memory pause active (only session_start/session_shutdown unpause).
    await cmd.handler("pause", { cwd: emptyDir, ui: { notify: () => {} } });
    sessionTree({}, extCtx);
    const callsAfterTree = retrieveCalls;
    await ctxHandler({ messages: [{ role: "user", content: "After branch switch", timestamp: 460 }] }, extCtx);
    assert.equal(retrieveCalls, callsAfterTree, "session_tree must not silently lift /memory pause");
    endHandler({ messages: [u4, a4Final] }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(extractCalls, 0, "session_tree must keep extraction paused");

    await cmd.handler("resume", { cwd: emptyDir, ui: { notify: () => {} } });
    endHandler({ messages: [u4, a4Final] }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(extractCalls, 1, "resumed session must re-enable extraction");

    // In-flight context recall across session_start must not pollute the new session (sessionEpoch guard).
    retrieveDelayMs = 80;
    const pendingTurn = ctxHandler({ messages: [{ role: "user", content: "Stale slow turn", timestamp: 470 }] }, extCtx);
    await new Promise((r) => setTimeout(r, 20));
    sessionStart({}, extCtx);
    const staleOut = await pendingTurn;
    assert.equal(staleOut, undefined, "in-flight recall from previous session epoch must be discarded");
    const lastAfterStale = [];
    await cmd.handler("last", { cwd: emptyDir, ui: { notify: (msg, level) => lastAfterStale.push({ msg, level }) } });
    assert.match(lastAfterStale[0].msg, /No memories were recalled on the last turn/);

    // 4. Persisted recall:no-model notice fired once on Turn 1, cleared on Turn 2 healthy recall,
    // and stays silent across a new session once set again.
    const setupNotes = notes.filter((n) => /lexical fallback/.test(n.msg));
    assert.equal(setupNotes.length, 1);
    noModel = true;
    sessionStart({}, extCtx);
    await ctxHandler({ messages: [{ role: "user", content: "Fresh session 1", timestamp: 500 }] }, extCtx);
    sessionStart({}, extCtx);
    await ctxHandler({ messages: [{ role: "user", content: "Fresh session 2", timestamp: 600 }] }, extCtx);
    assert.equal(notes.filter((n) => /lexical fallback/.test(n.msg)).length, 2, "no-model setup notice must persist across sessions once shown");

    // 5. Dangling symlink .ext-notices.json is never followed or replaced.
    const noticePath = path.join(emptyDir, ".ext-notices.json");
    const outsideTarget = path.join(emptyDir, "outside-dangling-target.json");
    fs.rmSync(noticePath, { force: true });
    fs.symlinkSync(outsideTarget, noticePath);
    sessionStart({}, extCtx);
    await ctxHandler({ messages: [{ role: "user", content: "Fresh session 3", timestamp: 700 }] }, extCtx);
    assert.equal(fs.existsSync(outsideTarget), false, "dangling .ext-notices.json symlink must never be written through");
    assert.equal(fs.lstatSync(noticePath).isSymbolicLink(), true, "dangling .ext-notices.json symlink must not be replaced");
  } finally {
    server.close();
    fs.rmSync(emptyDir, { recursive: true, force: true });
  }
});

test("normalizeGitRemoteUrl and resolveProjectScope normalize Git origin remotes while stripping credentials and preserving legacy aliases", () => {
  // 1. URL normalization cases: HTTPS, HTTP, SSH, SCP, git://, uppercase, ports, credentials, query/fragment, local rejection.
  assert.equal(normalizeGitRemoteUrl("https://github.com/FutureTea/tea-memory.git"), "github.com/futuretea/tea-memory");
  assert.equal(normalizeGitRemoteUrl("https://github.com/FutureTea/tea-memory/"), "github.com/futuretea/tea-memory");
  assert.equal(normalizeGitRemoteUrl("http://git.example.com:80/Team/App.git"), "git.example.com/team/app");
  assert.equal(normalizeGitRemoteUrl("https://git.example.com:443/Team/App.git"), "git.example.com/team/app");
  assert.equal(normalizeGitRemoteUrl("https://git.example.com:8443/Team/App.git"), "git.example.com:8443/team/app");
  assert.equal(normalizeGitRemoteUrl("ssh://git@github.com:22/futuretea/tea-memory.git"), "github.com/futuretea/tea-memory");
  assert.equal(normalizeGitRemoteUrl("ssh://git@git.example.com:2222/group/sub/repo.git"), "git.example.com:2222/group/sub/repo");
  assert.equal(normalizeGitRemoteUrl("git@github.com:FutureTea/tea-memory.git"), "github.com/futuretea/tea-memory");
  assert.equal(normalizeGitRemoteUrl("git://github.com/futuretea/tea-memory.git"), "github.com/futuretea/tea-memory");
  assert.equal(normalizeGitRemoteUrl("git://github.com:9418/futuretea/tea-memory.git"), "github.com/futuretea/tea-memory");
  assert.equal(
    normalizeGitRemoteUrl("https://demo-user:demo-pass@github.com/FutureTea/tea-memory.git?ref=main#top"),
    "github.com/futuretea/tea-memory",
  );
  // Local paths, file://, Windows drive paths, path traversal, and malformed credential-like SCP strings return null.
  for (const bad of [
    "",
    "   ",
    "/srv/git/tea-memory.git",
    "./local-repo.git",
    "../upstream.git",
    "~/repos/tea-memory.git",
    "file:///tmp/tea-memory.git",
    "C:\\repos\\tea-memory.git",
    "C:/repos/tea-memory.git",
    "C:repos/tea-memory.git",
    "https://github.com/org/../secret.git",
    "https://github.com/org/repo/..?a=1",
    "https://github.com/org/%2e%2e/repo.git",
    "bad:pass@github.com:org/repo.git",
    "git@github.com:.git",
  ]) {
    assert.equal(normalizeGitRemoteUrl(bad), null, `expected null for ${JSON.stringify(bad)}`);
  }

  const root = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-remote-"));
  try {
    // 2. Regular repo with multiple remotes, pushurl, quotes, and comments -> matches exact [remote "origin"] url.
    const repoA = path.join(root, "tea-memory-main");
    fs.mkdirSync(path.join(repoA, ".git", "worktrees", "wt-feat"), { recursive: true });
    fs.writeFileSync(
      path.join(repoA, ".git", "config"),
      [
        "[core]",
        "\trepositoryformatversion = 0",
        '[remote "upstream"]',
        "\turl = https://github.com/other/upstream.git",
        '[remote "origin-backup"]',
        "\turl = https://github.com/other/backup.git",
        '[remote "origin"]',
        "\tpushurl = git@github.com:wrong/push-only.git",
        '\turl = "https://demo-user:demo-pass@github.com/FutureTea/tea-memory.git" # main origin',
      ].join("\n") + "\n",
    );
    assert.deepEqual(resolveProjectScope(repoA), {
      projectId: "github.com/futuretea/tea-memory",
      projectAliases: ["tea-memory-main"],
    });
    assert.equal(resolveProjectId(repoA), "github.com/futuretea/tea-memory");

    // 3. Second clone in a differently named directory converges to the exact same canonical projectId.
    const repoB = path.join(root, "another-clone-name");
    fs.mkdirSync(path.join(repoB, ".git"), { recursive: true });
    fs.writeFileSync(path.join(repoB, ".git", "config"), '[remote "origin"]\n\turl = git@github.com:futuretea/tea-memory.git\n');
    assert.deepEqual(resolveProjectScope(repoB), {
      projectId: "github.com/futuretea/tea-memory",
      projectAliases: ["another-clone-name"],
    });

    // 4. Linked worktree reads commondir/config and inherits main repo legacy basename alias.
    const wt = path.join(root, "wt-feat-dir");
    fs.mkdirSync(path.join(wt, "sub"), { recursive: true });
    fs.writeFileSync(path.join(wt, ".git"), `gitdir: ${path.join(repoA, ".git", "worktrees", "wt-feat")}\n`);
    fs.writeFileSync(path.join(repoA, ".git", "worktrees", "wt-feat", "commondir"), "../..\n");
    assert.deepEqual(resolveProjectScope(path.join(wt, "sub")), {
      projectId: "github.com/futuretea/tea-memory",
      projectAliases: ["tea-memory-main"],
    });

    // 5. Bare repo worktree reads bare config and strips .git for legacy alias.
    const bare = path.join(root, "gamma-svc.git");
    fs.mkdirSync(path.join(bare, "worktrees", "w1"), { recursive: true });
    fs.writeFileSync(path.join(bare, "worktrees", "w1", "commondir"), "../..\n");
    fs.writeFileSync(path.join(bare, "config"), '[remote "origin"]\n\turl = ssh://git@git.example.com:2222/team/gamma-svc.git\n');
    const bareWt = path.join(root, "wt-gamma");
    fs.mkdirSync(bareWt, { recursive: true });
    fs.writeFileSync(path.join(bareWt, ".git"), `gitdir: ${path.join(bare, "worktrees", "w1")}\n`);
    assert.deepEqual(resolveProjectScope(bareWt), {
      projectId: "git.example.com:2222/team/gamma-svc",
      projectAliases: ["gamma-svc"],
    });

    // 6. Submodule reads its own gitdir/config and stays isolated from parent repo's origin.
    const subMod = path.join(repoA, "deps", "sub-pkg");
    const subGitDir = path.join(repoA, ".git", "modules", "deps", "sub-pkg");
    fs.mkdirSync(subGitDir, { recursive: true });
    fs.mkdirSync(subMod, { recursive: true });
    fs.writeFileSync(path.join(subMod, ".git"), "gitdir: ../../.git/modules/deps/sub-pkg\n");
    fs.writeFileSync(path.join(subGitDir, "config"), '[remote "origin"]\n\turl = https://github.com/vendor/sub-pkg.git\n');
    assert.deepEqual(resolveProjectScope(subMod), {
      projectId: "github.com/vendor/sub-pkg",
      projectAliases: ["sub-pkg"],
    });

    // 7. Local-path origin falls back cleanly to directory basename with no alias.
    const localOriginRepo = path.join(root, "local-only-app");
    fs.mkdirSync(path.join(localOriginRepo, ".git"), { recursive: true });
    fs.writeFileSync(path.join(localOriginRepo, ".git", "config"), '[remote "origin"]\n\turl = /tmp/bare-upstream.git\n');
    assert.deepEqual(resolveProjectScope(localOriginRepo), {
      projectId: "local-only-app",
      projectAliases: [],
    });
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("tea extension cross-turn recall dedup excludes live window IDs, expires after window, resets on compaction, and passes projectAliases", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-dedup-"));
  const dataDir = path.join(root, "data");
  const repoDir = path.join(root, "legacy-folder");
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(path.join(repoDir, ".git"), { recursive: true });
  fs.writeFileSync(path.join(repoDir, ".git", "config"), '[remote "origin"]\n\turl = git@github.com:futuretea/tea-memory.git\n');

  const token = "dedup-test-token";
  const allMems = [
    { id: "m1", content: "Prefer zero-CGO Go CLIs", score: 0.95 },
    { id: "m2", content: "Run make ci before finishing", score: 0.88 },
  ];
  const seen = [];
  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== token) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = chunks.length > 0 ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {};
      seen.push({ url: req.url, body });
      res.writeHead(200, { "Content-Type": "application/json" });
      if (req.url === "/api/memories/retrieve") {
        const excluded = new Set(Array.isArray(body.excludeIds) ? body.excludeIds : []);
        const hits = allMems.filter((m) => !excluded.has(m.id)).slice(0, 1);
        res.end(
          JSON.stringify({
            context: hits.length > 0 ? `## Relevant Memories\n1. ${hits[0].content}` : "",
            usedMemories: hits,
            byWords: false,
          }),
        );
        return;
      }
      if (req.url === "/api/memories/search") {
        res.end(JSON.stringify({ results: allMems, byWords: false }));
        return;
      }
      if (req.url === "/api/memories") {
        res.end(JSON.stringify({ memory: { id: "m-new" }, vectorStored: true }));
        return;
      }
      if (req.url === "/api/memories/extract") {
        res.end(JSON.stringify({ created: [], deleted: [] }));
        return;
      }
      res.end(JSON.stringify({}));
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;
  fs.writeFileSync(path.join(dataDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

  try {
    // Use a 2-turn dedup window to test exclusion, exhaustion, window expiry, compaction, and same-turn re-query.
    const { pi, handlers, commands } = createFakePi();
    registerTeaMemoryExtension(pi, { env: {}, dataDir, recallDedupTurns: 2 });
    const ctxHandler = handlers.get("context");
    const endHandler = handlers.get("agent_end");
    const cmd = commands.get("memory");
    const extCtx = { cwd: repoDir, ui: { notify: () => {} } };

    // Turn 1: recalls m1, sends normalized projectId + legacy projectAliases, no excludeIds.
    const u1 = { role: "user", content: "Turn 1", timestamp: 100 };
    const t1 = await ctxHandler({ messages: [u1] }, extCtx);
    assert.equal(t1.messages.length, 2);
    assert.match(t1.messages[1].content, /zero-CGO Go CLIs/);
    const r1Ts = t1.messages[1].timestamp;
    assert.equal(seen[0].body.projectId, "github.com/futuretea/tea-memory");
    assert.deepEqual(seen[0].body.projectAliases, ["legacy-folder"]);
    assert.equal(seen[0].body.excludeIds, undefined);

    // Turn 2: excludes m1 -> backfills m2 while preserving Turn 1's pinned block byte-identically.
    const a1 = { role: "assistant", content: "Ans 1" };
    const u2 = { role: "user", content: "Turn 2", timestamp: 200 };
    const t2 = await ctxHandler({ messages: [u1, a1, u2] }, extCtx);
    assert.deepEqual(seen[1].body.excludeIds, ["m1"]);
    assert.equal(t2.messages.length, 5);
    assert.equal(t2.messages[1].timestamp, r1Ts);
    assert.match(t2.messages[4].content, /Run make ci/);

    // Turn 3: excludes both m2 and m1 (window=2 covers U2 and U1) -> empty recall on U3, earlier pins intact.
    const a2 = { role: "assistant", content: "Ans 2" };
    const u3 = { role: "user", content: "Turn 3", timestamp: 300 };
    const t3 = await ctxHandler({ messages: [u1, a1, u2, a2, u3] }, extCtx);
    assert.deepEqual(new Set(seen[2].body.excludeIds), new Set(["m1", "m2"]));
    assert.equal(t3.messages.length, 7);
    assert.equal(t3.messages[6], u3);

    // Turn 4: window=2 covers only U3 (empty) and U2 (m2), so U1's m1 has expired and is recalled again.
    const a3 = { role: "assistant", content: "Ans 3" };
    const u4 = { role: "user", content: "Turn 4", timestamp: 400 };
    const t4 = await ctxHandler({ messages: [u1, a1, u2, a2, u3, a3, u4] }, extCtx);
    assert.deepEqual(seen[3].body.excludeIds, ["m2"]);
    assert.equal(t4.messages.length, 10);
    assert.match(t4.messages[9].content, /zero-CGO Go CLIs/);

    // Compaction drops earlier history -> U5 sees no live pinned turns in filtered, so excludeIds is omitted and m1 recalls cleanly.
    const u5 = { role: "user", content: "Turn 5 after compact", timestamp: 500 };
    const t5 = await ctxHandler({ messages: [{ role: "assistant", content: "Summary of prior turns" }, u5] }, extCtx);
    assert.equal(seen[4].body.excludeIds, undefined);
    assert.equal(t5.messages.length, 3);
    assert.match(t5.messages[2].content, /zero-CGO Go CLIs/);

    // Same-turn re-query (cwd switched before assistant replied) must never exclude its own prior pin at activeUserIdx.
    const otherDir = path.join(root, "plain-dir");
    fs.mkdirSync(otherDir, { recursive: true });
    await ctxHandler({ messages: [{ role: "assistant", content: "Summary of prior turns" }, u5] }, { cwd: otherDir });
    assert.equal(seen[5].body.excludeIds, undefined);
    assert.equal(seen[5].body.projectId, "plain-dir");

    // session_tree branch rewind clears dedup exclusions cleanly.
    const sessionTree = handlers.get("session_tree");
    sessionTree({}, extCtx);
    const beforeTreeCount = seen.length;
    await ctxHandler({ messages: [u1] }, extCtx);
    assert.equal(seen[beforeTreeCount].body.excludeIds, undefined);

    // Manual /memory search sends projectAliases and NEVER sends excludeIds; /memory add uses canonical projectId.
    await cmd.handler("search sqlite", extCtx);
    const searchReq = seen.find((r) => r.url === "/api/memories/search");
    assert.equal(searchReq.body.projectId, "github.com/futuretea/tea-memory");
    assert.deepEqual(searchReq.body.projectAliases, ["legacy-folder"]);
    assert.equal(searchReq.body.excludeIds, undefined);

    await cmd.handler("add Keep zero CGO", extCtx);
    const addReq = seen.find((r) => r.url === "/api/memories");
    assert.equal(addReq.body.projectId, "github.com/futuretea/tea-memory");

    // agent_end sends canonical projectId + projectAliases.
    endHandler(
      { messages: [{ role: "user", content: "Remember Go", timestamp: 600 }, { role: "assistant", content: "Ok", timestamp: 601 }] },
      extCtx,
    );
    await new Promise((r) => setTimeout(r, 120));
    const extractReq = seen.find((r) => r.url === "/api/memories/extract");
    assert.equal(extractReq.body.projectId, "github.com/futuretea/tea-memory");
    assert.deepEqual(extractReq.body.projectAliases, ["legacy-folder"]);

    // recallDedupTurns: 0 disables dedup completely.
    const { pi: piNoDedup, handlers: hNoDedup } = createFakePi();
    registerTeaMemoryExtension(piNoDedup, { env: {}, dataDir, recallDedupTurns: 0 });
    const ctxNoDedup = hNoDedup.get("context");
    const beforeCount = seen.length;
    await ctxNoDedup({ messages: [u1] }, extCtx);
    await ctxNoDedup({ messages: [u1, a1, u2] }, extCtx);
    assert.equal(seen[beforeCount + 1].body.excludeIds, undefined);
  } finally {
    server.close();
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("resolveRecallTimeoutMs coordinates extension HTTP budget with rewriteTimeoutMs and prevents rewrite timeouts from breaking vector recall", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-timeout-"));
  const dataDir = path.join(root, "data");
  fs.mkdirSync(dataDir, { recursive: true });

  const writeCfg = (memoryObj) => {
    fs.writeFileSync(path.join(dataDir, "config.json"), JSON.stringify({ memory: memoryObj }), { mode: 0o600 });
  };

  try {
    // 1. Missing config.json -> base 2500ms.
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 2500);

    // 2. queryRewriting=false (default) -> stays at base 2500ms even with large rewriteTimeoutMs.
    writeCfg({ queryRewriting: false, llmModel: "openai:gpt-4o", rewriteTimeoutMs: 8000 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 2500);

    // 3. queryRewriting=true with fallback llmModel + default rewriteTimeoutMs (3000) -> 3000 + 2000 = 5000ms.
    writeCfg({ queryRewriting: true, llmModel: "openai:gpt-4o" });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 5000);

    // 4. queryRewriting=true with dedicated rewriteModel + custom rewriteTimeoutMs (6000) -> 8000ms.
    writeCfg({ queryRewriting: true, rewriteModel: "google:gemini-2.5-flash", rewriteTimeoutMs: 6000 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 8000);

    // 5. queryRewriting=true with rewriteModel="disabled" (even when llmModel is set) -> base 2500ms.
    writeCfg({ queryRewriting: true, llmModel: "openai:gpt-4o", rewriteModel: "disabled", rewriteTimeoutMs: 6000 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 2500);

    // 6. queryRewriting=true with no rewriteModel and no llmModel -> base 2500ms.
    writeCfg({ queryRewriting: true, rewriteTimeoutMs: 6000 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 2500);

    // 7. Env overrides TEA_MEMORY_REWRITE_MODEL and TEA_MEMORY_REWRITE_TIMEOUT_MS coordinate budget.
    assert.equal(
      resolveRecallTimeoutMs(dataDir, {
        TEA_MEMORY_REWRITE_MODEL: "openai:gpt-4o-mini",
        TEA_MEMORY_REWRITE_TIMEOUT_MS: "4500",
      }),
      6500,
    );

    // 8. Clamping: huge rewriteTimeoutMs clamps to 30000 (+2000 = 32000); tiny keeps base floor 2500ms;
    // env=0 falls back to config.json; fractional explicitTimeoutMs < 1 never disables timeout.
    writeCfg({ queryRewriting: true, rewriteModel: "openai:gpt-4o-mini", rewriteTimeoutMs: 6000 });
    assert.equal(resolveRecallTimeoutMs(dataDir, { TEA_MEMORY_REWRITE_TIMEOUT_MS: "0" }), 8000);
    writeCfg({ queryRewriting: true, rewriteModel: "openai:gpt-4o-mini", rewriteTimeoutMs: 90000 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 32000);
    writeCfg({ queryRewriting: true, rewriteModel: "openai:gpt-4o-mini", rewriteTimeoutMs: 200 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 2500);
    assert.equal(resolveRecallTimeoutMs(dataDir, {}, 0.5), 2500);
    assert.equal(resolveRecallTimeoutMs(dataDir, {}, 1234), 1234);

    // 9. Symlinked config.json is refused and falls back safely to base 2500ms.
    const realCfg = path.join(root, "outside-config.json");
    fs.writeFileSync(realCfg, JSON.stringify({ memory: { queryRewriting: true, llmModel: "openai:gpt-4o", rewriteTimeoutMs: 9000 } }));
    fs.rmSync(path.join(dataDir, "config.json"), { force: true });
    fs.symlinkSync(realCfg, path.join(dataDir, "config.json"));
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 2500);
    fs.rmSync(path.join(dataDir, "config.json"), { force: true });

    // 10. End-to-end budget coordination: daemon takes 2650ms (slow rewrite hitting 2600ms timeout + 50ms fallback vector search),
    // which exceeds the legacy hardcoded 2500ms limit, yet succeeds cleanly under the coordinated 4600ms budget without warnings.
    writeCfg({ queryRewriting: true, rewriteModel: "openai:slow-rewrite", rewriteTimeoutMs: 2600 });
    assert.equal(resolveRecallTimeoutMs(dataDir, {}), 4600);

    const token = "coord-timeout-token";
    const server = http.createServer((req, res) => {
      if (req.headers["x-tea-memory-token"] !== token) {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "unauthorized" }));
        return;
      }
      if (req.url === "/api/memories/retrieve") {
        setTimeout(() => {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              context: "## Relevant Memories\n1. Fallback vector recall succeeded",
              usedMemories: [{ id: "m-fallback", content: "Fallback vector recall succeeded", score: 0.91 }],
              byWords: false,
            }),
          );
        }, 2650);
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({}));
    });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const addr = `127.0.0.1:${server.address().port}`;
    fs.writeFileSync(path.join(dataDir, "daemon.json"), JSON.stringify({ pid: process.pid, addr, token }), { mode: 0o600 });

    try {
      const { pi, handlers } = createFakePi();
      registerTeaMemoryExtension(pi, { env: {}, dataDir });
      const ctxHandler = handlers.get("context");
      const notes = [];
      const out = await ctxHandler(
        { messages: [{ role: "user", content: "Test rewrite fallback budget", timestamp: 100 }] },
        { cwd: root, ui: { notify: (msg, level) => notes.push({ msg, level }) } },
      );
      assert.ok(out && Array.isArray(out.messages), "coordinated timeout must preserve fallback vector recall past 2500ms");
      assert.equal(out.messages.length, 2);
      assert.match(out.messages[1].content, /Fallback vector recall succeeded/);
      assert.equal(notes.length, 0, `expected zero degradation warnings on clean fallback, got ${JSON.stringify(notes)}`);
    } finally {
      server.close();
    }
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
