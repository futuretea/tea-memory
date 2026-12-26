#!/usr/bin/env node
/**
 * Stages publishable npm packages for @futuretea/tea-memory and its 4 Unix
 * platform binary packages (darwin-arm64, darwin-x64, linux-x64, linux-arm64).
 *
 * Uses Node.js 22.18+ built-in stripTypeScriptTypes so the extension stays a
 * single TypeScript source of truth under integrations/tea/ while publishing
 * standard Node/bundler-compatible ESM (.mjs + .d.ts) with zero npm deps.
 */

import fs from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const REPO_URL = "git+https://github.com/futuretea/tea-memory.git";
const HOMEPAGE_URL = "https://github.com/futuretea/tea-memory#readme";
const BUGS_URL = "https://github.com/futuretea/tea-memory/issues";
const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;

export const ALL_TARGETS = Object.freeze([
  { id: "darwin-arm64", os: "darwin", cpu: "arm64", pkg: "@futuretea/tea-memory-darwin-arm64" },
  { id: "darwin-x64", os: "darwin", cpu: "x64", pkg: "@futuretea/tea-memory-darwin-x64" },
  { id: "linux-x64", os: "linux", cpu: "x64", pkg: "@futuretea/tea-memory-linux-x64" },
  { id: "linux-arm64", os: "linux", cpu: "arm64", pkg: "@futuretea/tea-memory-linux-arm64" },
]);

const EXT_SOURCE_FILES = ["daemon-client.ts", "project-id.ts", "memory-commands.ts", "tea-memory-ext.ts"];

function parseArgs(argv) {
  const opts = { version: "", binDir: "", outDir: "", targets: "" };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--version") opts.version = argv[++i] ?? "";
    else if (a === "--bin-dir") opts.binDir = argv[++i] ?? "";
    else if (a === "--out") opts.outDir = argv[++i] ?? "";
    else if (a === "--targets") opts.targets = argv[++i] ?? "";
    else throw new Error(`unknown argument: ${a}`);
  }
  if (!opts.version || !SEMVER_RE.test(opts.version)) {
    throw new Error(`valid semver --version is required (got ${JSON.stringify(opts.version)})`);
  }
  if (!opts.binDir) throw new Error("--bin-dir is required");
  if (!opts.outDir) throw new Error("--out is required");
  return opts;
}

function selectTargets(rawTargets) {
  if (!rawTargets.trim()) return [...ALL_TARGETS];
  const wanted = rawTargets.split(",").map((s) => s.trim()).filter(Boolean);
  return wanted.map((id) => {
    const found = ALL_TARGETS.find((t) => t.id === id);
    if (!found) throw new Error(`unsupported target: ${id}`);
    return found;
  });
}

function writeJSON(filePath, value) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, JSON.stringify(value, null, 2) + "\n", "utf8");
}

function copyLegalFiles(destDir) {
  for (const name of ["LICENSE", "THIRD_PARTY_NOTICES.md"]) {
    fs.copyFileSync(path.join(REPO_ROOT, name), path.join(destDir, name));
  }
}

function stagePlatformPackage(target, version, binDir, outDir) {
  const srcBin = path.join(binDir, `tea-memory-${target.id}`);
  if (!fs.existsSync(srcBin)) {
    throw new Error(`missing binary for ${target.id}: ${srcBin}`);
  }
  const pkgDir = path.join(outDir, `tea-memory-${target.id}`);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "bin"), { recursive: true });

  const destBin = path.join(pkgDir, "bin", "tea-memory");
  fs.copyFileSync(srcBin, destBin);
  fs.chmodSync(destBin, 0o755);
  copyLegalFiles(pkgDir);

  writeJSON(path.join(pkgDir, "package.json"), {
    name: target.pkg,
    version,
    description: `Prebuilt zero-CGO tea-memory binary for ${target.id}`,
    license: "MIT",
    homepage: HOMEPAGE_URL,
    bugs: { url: BUGS_URL },
    repository: { type: "git", url: REPO_URL },
    os: [target.os],
    cpu: [target.cpu],
    preferUnplugged: true,
    files: ["bin/tea-memory", "LICENSE", "THIRD_PARTY_NOTICES.md"],
  });
  return pkgDir;
}

function compileExtensionToMjs(extOutDir) {
  fs.mkdirSync(extOutDir, { recursive: true });
  for (const file of EXT_SOURCE_FILES) {
    const src = fs.readFileSync(path.join(REPO_ROOT, "integrations", "tea", file), "utf8");
    const stripped = stripTypeScriptTypes(src, { mode: "strip" });
    const rewritten = stripped.replace(/(from\s+["']\.\/(?:daemon-client|project-id|memory-commands|tea-memory-ext))\.ts(["'])/g, "$1.mjs$2");
    fs.writeFileSync(path.join(extOutDir, file.replace(/\.ts$/, ".mjs")), rewritten, "utf8");
  }
}

function stageAggregatePackage(version, outDir) {
  const pkgDir = path.join(outDir, "tea-memory");
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "bin"), { recursive: true });

  const tplDir = path.join(REPO_ROOT, "npm", "tea-memory");
  for (const name of ["index.mjs", "index.d.ts", "README.md"]) {
    fs.copyFileSync(path.join(tplDir, name), path.join(pkgDir, name));
  }
  const destShim = path.join(pkgDir, "bin", "tea-memory.mjs");
  fs.copyFileSync(path.join(tplDir, "bin", "tea-memory.mjs"), destShim);
  fs.chmodSync(destShim, 0o755);

  compileExtensionToMjs(path.join(pkgDir, "ext"));
  copyLegalFiles(pkgDir);

  const optionalDependencies = {};
  for (const t of ALL_TARGETS) {
    optionalDependencies[t.pkg] = version;
  }

  writeJSON(path.join(pkgDir, "package.json"), {
    name: "@futuretea/tea-memory",
    version,
    description: "Local semantic memory service and @futuretea/tea extension (zero-CGO binary + Node.js API)",
    license: "MIT",
    type: "module",
    engines: { node: ">=22.18.0" },
    homepage: HOMEPAGE_URL,
    bugs: { url: BUGS_URL },
    repository: { type: "git", url: REPO_URL },
    keywords: ["ai-agents", "memory", "mcp", "semantic-search", "sqlite", "onnx", "local-first", "tea"],
    exports: {
      ".": {
        types: "./index.d.ts",
        import: "./index.mjs",
      },
    },
    bin: {
      "tea-memory": "./bin/tea-memory.mjs",
    },
    optionalDependencies,
    files: ["index.mjs", "index.d.ts", "bin/tea-memory.mjs", "ext/", "LICENSE", "THIRD_PARTY_NOTICES.md", "README.md"],
  });
  return pkgDir;
}

export function stageNpmPackages({ version, binDir, outDir, targets = "" }) {
  const selected = selectTargets(targets);
  fs.mkdirSync(outDir, { recursive: true });
  const stagedPlatforms = selected.map((t) => stagePlatformPackage(t, version, binDir, outDir));
  const stagedMain = stageAggregatePackage(version, outDir);
  return { stagedMain, stagedPlatforms };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const opts = parseArgs(process.argv.slice(2));
  const res = stageNpmPackages(opts);
  process.stdout.write(JSON.stringify(res, null, 2) + "\n");
}
