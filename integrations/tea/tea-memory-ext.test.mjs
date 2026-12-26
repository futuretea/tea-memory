import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import registerTeaMemoryExtension, { isOlderDaemonVersion, normalizeExtensionOptions, resolveDataDir, resolveProjectId } from "./tea-memory-ext.ts";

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

    // 4. Unconfigured LLM warns ONCE across repeated turns, then resets on session_start.
    scenario = "no-llm";
    endHandler({ messages: turnMsgs }, extCtx);
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(notes.length, 2);
    assert.match(notes[1].msg, /no LLM model configured.*tea-memory init/);

    sessionStart({}, extCtx);
    endHandler({ messages: turnMsgs }, extCtx);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(notes.length, 3, "expected warning to re-arm after session_start");

    // 5. Extract non-reconnectable failures (HTTP 500 or 4xx/timeout) warn as extract:failed, NOT daemon:unavailable.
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
