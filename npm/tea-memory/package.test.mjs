import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import { ALL_TARGETS, stageNpmPackages } from "../../scripts/stage-npm-packages.mjs";

test("stage-npm-packages produces node_modules-compatible @futuretea/tea-memory with binary resolution, CLI shim, and auto-upgrade", async () => {
  const tmpRoot = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "tea-mem-npm-stage-")));
  const binDir = path.join(tmpRoot, "bins");
  const scopeDir = path.join(tmpRoot, "node_modules", "@futuretea");
  const dataDir = path.join(tmpRoot, "data");
  fs.mkdirSync(binDir, { recursive: true });
  fs.mkdirSync(dataDir, { recursive: true });

  const oldToken = "old-token";
  const newToken = "upgraded-token";
  const server = http.createServer((req, res) => {
    if (req.headers["x-tea-memory-token"] !== newToken) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    if (req.url === "/api/memories/status") {
      res.end(JSON.stringify({ ready: true, activeEmbeddingModel: "local:multilingual-e5-small", needsRebuild: false }));
      return;
    }
    if (req.url === "/api/memories/stats") {
      res.end(JSON.stringify({ total: 5, withVectors: 5, archiveTotal: 0 }));
      return;
    }
    res.end(JSON.stringify({}));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = `127.0.0.1:${server.address().port}`;

  // Create executable mock binaries for all 4 Unix targets.
  for (const t of ALL_TARGETS) {
    const p = path.join(binDir, `tea-memory-${t.id}`);
    fs.writeFileSync(
      p,
      `#!/bin/sh
if [ "$1" = "version" ]; then
  printf 'tea-memory 0.2.0 (%s)\\n' "${t.id}"
  exit 0
fi
if [ "$3" = "daemon" ] && [ "$4" = "restart" ]; then
  printf '%s' '{"pid":99,"addr":"${addr}","token":"${newToken}","version":"0.2.0"}' > "$2/daemon.json"
  printf '%s\\n' '{"restarted":true,"version":"0.2.0"}'
  exit 0
fi
exit 1
`,
      { mode: 0o755 },
    );
  }

  try {
    stageNpmPackages({ version: "0.2.0", binDir, outDir: scopeDir });

    // 1. Validate manifests and attribution files for all 4 platform packages + aggregate package.
    for (const t of ALL_TARGETS) {
      const pDir = path.join(scopeDir, `tea-memory-${t.id}`);
      const pkg = JSON.parse(fs.readFileSync(path.join(pDir, "package.json"), "utf8"));
      assert.equal(pkg.name, t.pkg);
      assert.equal(pkg.version, "0.2.0");
      assert.deepEqual(pkg.os, [t.os]);
      assert.deepEqual(pkg.cpu, [t.cpu]);
      assert.equal(pkg.preferUnplugged, true);
      assert.ok(fs.existsSync(path.join(pDir, "LICENSE")));
      assert.ok(fs.existsSync(path.join(pDir, "THIRD_PARTY_NOTICES.md")));
      assert.ok((fs.statSync(path.join(pDir, "bin", "tea-memory")).mode & 0o111) !== 0);
    }

    const mainDir = path.join(scopeDir, "tea-memory");
    const mainPkg = JSON.parse(fs.readFileSync(path.join(mainDir, "package.json"), "utf8"));
    assert.equal(mainPkg.name, "@futuretea/tea-memory");
    assert.equal(mainPkg.version, "0.2.0");
    assert.equal(mainPkg.homepage, "https://github.com/futuretea/tea-memory#readme");
    assert.equal(mainPkg.bugs?.url, "https://github.com/futuretea/tea-memory/issues");
    assert.ok(Array.isArray(mainPkg.keywords) && mainPkg.keywords.includes("mcp"));
    assert.equal(Object.keys(mainPkg.optionalDependencies).length, 4);
    for (const t of ALL_TARGETS) {
      assert.equal(mainPkg.optionalDependencies[t.pkg], "0.2.0");
    }
    assert.ok(fs.existsSync(path.join(mainDir, "index.d.ts")));
    assert.ok(fs.existsSync(path.join(mainDir, "ext", "project-id.mjs")));
    assert.ok(fs.existsSync(path.join(mainDir, "ext", "tea-memory-ext.mjs")));

    // 2. Direct ESM import from inside node_modules/ must succeed in Node without type-stripping errors.
    const mod = await import(`${pathToFileURL(path.join(mainDir, "index.mjs")).href}?t=${Date.now()}`);
    assert.equal(mod.PACKAGE_VERSION, "0.2.0");
    assert.equal(mod.SUPPORTED_TARGETS.length, 4);
    assert.equal(mod.normalizeGitRemoteUrl("git@github.com:FutureTea/tea-memory.git"), "github.com/futuretea/tea-memory");
    assert.deepEqual(mod.resolveProjectScope(tmpRoot), { projectId: path.basename(tmpRoot), projectAliases: [] });
    assert.equal(mod.resolveRecallTimeoutMs(dataDir, {}), 2500);

    // 3. Binary resolution: platform match, TEA_MEMORY_BIN override, and unsupported platform fallback.
    const currentId = `${process.platform}-${process.arch}`;
    const resolved = mod.resolveBinaryPath({ env: {} });
    if (ALL_TARGETS.some((t) => t.id === currentId)) {
      assert.equal(resolved, path.join(scopeDir, `tea-memory-${currentId}`, "bin", "tea-memory"));
    }
    assert.equal(mod.resolveBinaryPath({ env: { TEA_MEMORY_BIN: "/custom/bin" } }), "/custom/bin");
    assert.equal(mod.resolveBinaryPath({ env: {}, platform: "win32", arch: "x64" }), null);

    // 4. CLI bin shim executes the resolved platform binary and forwards output.
    if (ALL_TARGETS.some((t) => t.id === currentId)) {
      const shimOut = execFileSync(process.execPath, [path.join(mainDir, "bin", "tea-memory.mjs"), "version"], {
        env: { ...process.env, TEA_MEMORY_BIN: "" },
        encoding: "utf8",
      });
      assert.match(shimOut, new RegExp(`tea-memory 0\\.2\\.0 \\(${currentId}\\)`));
    }

    // 5. Embedded registerTeaMemoryExtension defaults standbyWhenUninitialized=true (silent on empty dataDir),
    // then defaults binPath + expectedVersion and upgrades an older daemon once initialized.
    if (ALL_TARGETS.some((t) => t.id === currentId)) {
      const standbyHandlers = new Map();
      const standbyCmds = new Map();
      const standbyPi = {
        on(ev, fn) { standbyHandlers.set(ev, fn); },
        registerCommand(name, opts) { standbyCmds.set(name, opts); },
      };
      mod.registerTeaMemoryExtension(standbyPi, { env: {}, dataDir });
      assert.equal(mod.isMemoryInitialized(dataDir), false);
      const standbyNotes = [];
      const standbyCtx = { cwd: tmpRoot, ui: { notify: (msg, level) => standbyNotes.push({ msg, level }) } };
      assert.equal(await standbyHandlers.get("context")({ messages: [{ role: "user", content: "hi" }] }, standbyCtx), undefined);
      await standbyCmds.get("memory").handler("status", standbyCtx);
      assert.equal(standbyNotes.length, 1);
      assert.match(standbyNotes[0].msg, /in standby/);

      // Explicit standbyWhenUninitialized: false overrides the embedded default.
      const eagerHandlers = new Map();
      const eagerPi = { on(ev, fn) { eagerHandlers.set(ev, fn); }, registerCommand() {} };
      const eagerNotes = [];
      mod.registerTeaMemoryExtension(eagerPi, {
        env: {},
        dataDir,
        binPath: path.join(dataDir, "missing-bin"),
        standbyWhenUninitialized: false,
      });
      await eagerHandlers.get("context")(
        { messages: [{ role: "user", content: "hi" }] },
        { cwd: tmpRoot, ui: { notify: (msg, level) => eagerNotes.push({ msg, level }) } },
      );
      assert.equal(eagerNotes.length, 1);
      assert.match(eagerNotes[0].msg, /daemon is unavailable/);

      fs.writeFileSync(
        path.join(dataDir, "daemon.json"),
        JSON.stringify({ pid: 1, addr, token: oldToken, version: "0.1.0" }),
        { mode: 0o600 },
      );
      assert.equal(mod.isMemoryInitialized(dataDir), true);
      const commands = new Map();
      const pi = {
        on() {},
        registerCommand(name, opts) {
          commands.set(name, opts);
        },
      };
      mod.registerTeaMemoryExtension(pi, { env: {}, dataDir });
      const notes = [];
      await commands.get("memory").handler("status", {
        cwd: tmpRoot,
        ui: { notify: (msg, level) => notes.push({ msg, level }) },
      });
      assert.equal(notes.length, 1);
      assert.match(notes[0].msg, /ready=true total=5 vectors=5/);

      // 6. CLI shim forwards SIGTERM cleanly to long-lived child processes without orphaning them.
      const termFile = path.join(tmpRoot, "child-got-sigterm");
      const signalBin = path.join(tmpRoot, "signal-child.sh");
      fs.writeFileSync(
        signalBin,
        `#!/bin/sh
trap 'printf "terminated" > "${termFile}"; exit 0' TERM
printf 'ready\\n'
while :; do sleep 0.05; done
`,
        { mode: 0o755 },
      );
      const shimProc = spawn(process.execPath, [path.join(mainDir, "bin", "tea-memory.mjs")], {
        env: { ...process.env, TEA_MEMORY_BIN: signalBin },
        stdio: ["ignore", "pipe", "pipe"],
      });
      try {
        let stderrText = "";
        shimProc.stderr.on("data", (chunk) => { stderrText += chunk.toString("utf8"); });
        const exitPromise = new Promise((resolve) => shimProc.once("exit", (code, sig) => resolve({ code, sig })));
        await new Promise((resolve, reject) => {
          let stdoutText = "";
          const timer = setTimeout(() => reject(new Error(`child did not emit ready within 10s (stderr=${stderrText})`)), 10_000);
          shimProc.stdout.on("data", (chunk) => {
            stdoutText += chunk.toString("utf8");
            if (stdoutText.includes("ready")) {
              clearTimeout(timer);
              resolve();
            }
          });
          shimProc.once("exit", (code, sig) => {
            clearTimeout(timer);
            reject(new Error(`child exited before ready (code=${code} sig=${sig} stderr=${stderrText})`));
          });
        });
        shimProc.kill("SIGTERM");
        const exited = await exitPromise;
        assert.equal(exited.code, 0, `expected child to handle forwarded SIGTERM cleanly, got ${JSON.stringify(exited)}`);
        assert.equal(fs.readFileSync(termFile, "utf8"), "terminated");
      } finally {
        if (shimProc.exitCode === null && shimProc.signalCode === null) shimProc.kill("SIGKILL");
      }
    }
  } finally {
    server.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
