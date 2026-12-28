import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import registerTeaMemoryExtension from "./tea-memory-ext.ts";

async function captureExtraction(t) {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "tea-extract-"));
  t.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
  const requests = [];
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    if (req.method === "POST" && req.url === "/api/memories/extract") {
      requests.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
    }
    if (Number(req.headers["content-length"]) > 4 * 1024 * 1024) {
      res.writeHead(400).end(JSON.stringify({ error: "request body too large" }));
      return;
    }
    res.end("{}");
  });
  await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  const addr = `127.0.0.1:${server.address().port}`;
  fs.writeFileSync(path.join(dataDir, "daemon.json"), JSON.stringify({ addr, token: "fixture" }), { mode: 0o600 });
  const hooks = new Map();
  registerTeaMemoryExtension({ on: (event, fn) => hooks.set(event, fn), registerCommand() {} }, { dataDir });
  return { hooks, dataDir, requests };
}

for (const narrated of [0, 1, 3]) {
  test(`agent_end retains the request and final answer across three tool calls (${narrated} narrated)`, async (t) => {
    const { hooks, dataDir, requests } = await captureExtraction(t);

    const request = "Always use Mermaid for diagrams.\nLabel the nodes in Chinese.";
    const answer = "Done. The diagram is ready.";
    const messages = [{ role: "user", timestamp: 100, content: [{ type: "text", text: request }] }];
    for (let i = 0; i < 3; i++) {
      const content = [{ type: "toolCall", name: "check", id: String(i) }];
      if (i < narrated) content.unshift({ type: "text", text: "Checking the diagram…" });
      messages.push({ role: "assistant", content, stopReason: "toolUse" });
      messages.push({ role: "toolResult", content: "Tool output" });
    }
    messages.push({ role: "assistant", timestamp: 200, content: [{ type: "text", text: answer }], stopReason: "stop" });
    hooks.get("agent_end")({ messages }, { cwd: dataDir });

    await t.waitFor(() => assert.equal(requests.length, 1, "expected a background extraction request"));
    assert.equal(requests[0].auto, true);
    assert.deepEqual(requests[0].messages.map(({ role, content, id, sentAt }) => ({ role, content, id, sentAt })), [
      { role: "user", content: request, id: "m-100", sentAt: new Date(100).toISOString() },
      { role: "assistant", content: answer, id: "m-200", sentAt: new Date(200).toISOString() },
    ]);
  });
}

for (const oversized of [false, true]) {
  test(oversized ? "oversized runs send just the latest complete exchange" : "normal runs leave the message window to the service", async (t) => {
    const { hooks, dataDir, requests } = await captureExtraction(t);
    const old = oversized ? "图".repeat(1_400_000) : "First question";
    const messages = [
      { role: "user", content: old },
      { role: "assistant", content: "First answer" },
      { role: "user", content: "Follow-up" },
      { role: "assistant", content: "Second answer" },
      { role: "user", content: "Always use Chinese labels.", timestamp: 300 },
      { role: "assistant", content: "Progress only", stopReason: "toolUse" },
      { role: "assistant", content: [{ type: "text", text: "Checking" }, { type: "toolCall", name: "read" }] },
      { role: "assistant", content: "Updated the labels.", timestamp: 400 },
    ];
    hooks.get("agent_end")({ messages }, { cwd: dataDir });
    await t.waitFor(() => assert.equal(requests.length, 1));
    const sent = requests[0].messages;
    assert.equal(sent.length, oversized ? 2 : 6);
    assert.deepEqual(sent.slice(-2).map(({ role, content, id }) => [role, content, id]), [
      ["user", "Always use Chinese labels.", "m-300"],
      ["assistant", "Updated the labels.", "m-400"],
    ]);
    if (!oversized) assert.deepEqual(sent.slice(0, 4).map((m) => m.content), [old, "First answer", "Follow-up", "Second answer"]);
  });
}

test("an oversized latest exchange surfaces the daemon error without clipping either message", async (t) => {
  const { hooks, dataDir, requests } = await captureExtraction(t);
  const question = "图".repeat(700_000);
  const answer = "表".repeat(700_000);
  const messages = [
    { role: "user", content: "Earlier question" },
    { role: "assistant", content: "Earlier answer" },
    { role: "user", content: question },
    { role: "assistant", content: answer },
  ];
  const notes = [];
  hooks.get("agent_end")({ messages }, { cwd: dataDir, ui: { notify: (msg) => notes.push(msg) } });
  await t.waitFor(() => assert.equal(notes.length, 1));
  assert.match(notes[0], /auto-extraction failed.*400.*request body too large/);
  assert.equal(requests.length, 1);
  const sent = requests[0].messages;
  assert.equal(sent.length, 2);
  assert.ok(sent[0].content === question && sent[1].content === answer, "the complete pair must reach the daemon");
});
