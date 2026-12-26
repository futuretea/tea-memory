/**
 * Pure-filesystem Git project identity resolution for @futuretea/tea.
 *
 * Normalizes non-local `[remote "origin"]` URLs into credential-free lowercase
 * `host/owner/repo` IDs while preserving linked-worktree consolidation,
 * submodule isolation, and legacy directory-basename aliases.
 */

import fs from "node:fs";
import path from "node:path";

export interface ProjectScope {
  projectId: string;
  projectAliases: string[];
}

const MAX_GIT_POINTER_BYTES = 8192;
const MAX_GIT_CONFIG_BYTES = 65_536;
const MAX_PARENT_WALK = 12;

const DEFAULT_PORTS: Record<string, string> = {
  "http:": "80",
  "https:": "443",
  "ssh:": "22",
  "git:": "9418",
};
const SUPPORTED_PROTOCOLS = new Set(Object.keys(DEFAULT_PORTS));

function normalizeRepoPath(rawPath: string): string | null {
  let cleaned = rawPath.replace(/\\/g, "/").replace(/^\/+/, "").replace(/\/+$/, "");
  cleaned = cleaned.replace(/\.git$/i, "").replace(/\/+$/, "");
  if (!cleaned || /[\x00-\x20\x7f]/.test(cleaned)) return null;
  const parts = cleaned.split("/").filter(Boolean);
  if (parts.length === 0 || parts.some((p) => p === "." || p === "..")) return null;
  return parts.join("/").toLowerCase();
}

function normalizeUrlRemote(raw: string): string | null {
  let u: URL;
  try {
    u = new URL(raw);
  } catch {
    return null;
  }
  if (!SUPPORTED_PROTOCOLS.has(u.protocol)) return null;
  const host = u.hostname.toLowerCase();
  if (!host || /[\x00-\x20\x7f]/.test(host)) return null;
  const repoPath = normalizeRepoPath(u.pathname);
  if (!repoPath) return null;
  const port = u.port && u.port !== DEFAULT_PORTS[u.protocol] ? `:${u.port}` : "";
  return `${host}${port}/${repoPath}`;
}

function normalizeScpRemote(raw: string): string | null {
  const colon = raw.indexOf(":");
  if (colon <= 0) return null;
  const at = raw.indexOf("@");
  if (at > colon) return null;
  let host = raw.slice(0, colon);
  if (at >= 0) {
    const user = raw.slice(0, at);
    if (!user || /[/:@\s]/.test(user)) return null;
    host = raw.slice(at + 1, colon);
  }
  const rest = raw.slice(colon + 1);
  if (!host || !/^[A-Za-z0-9._-]+$/.test(host)) return null;
  if (at < 0 && host.length === 1) return null;
  if (rest.includes("@") || rest.includes(":")) return null;
  const repoPath = normalizeRepoPath(rest.split(/[?#]/, 1)[0]);
  if (!repoPath) return null;
  return `${host.toLowerCase()}/${repoPath}`;
}

export function normalizeGitRemoteUrl(raw: string): string | null {
  const s = raw.trim().replace(/^"(.*)"$/, "$1").trim();
  if (!s || /[\x00-\x1f\x7f]/.test(s)) return null;
  if (/(?:^|[\\/])(?:\.\.|%2e%2e)(?:$|[\\/?#])/i.test(s)) return null;
  if (s.startsWith("/") || s.startsWith("./") || s.startsWith("../") || s.startsWith("~") || /^[A-Za-z]:[\\/]/.test(s)) {
    return null;
  }
  if (/^[A-Za-z][A-Za-z0-9+.-]*:\/\//.test(s)) {
    return normalizeUrlRemote(s);
  }
  return normalizeScpRemote(s);
}

function parseGitConfigValue(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  let out = "";
  let inQuotes = false;
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i];
    if (ch === "\\" && i + 1 < trimmed.length) {
      out += trimmed[i + 1];
      i += 1;
      continue;
    }
    if (ch === '"') {
      inQuotes = !inQuotes;
      continue;
    }
    if (!inQuotes && (ch === "#" || ch === ";")) break;
    out += ch;
  }
  return out.trim();
}

function readOriginRemoteUrl(configPath: string): string | null {
  let content: string;
  try {
    const st = fs.statSync(configPath);
    if (!st.isFile() || st.size > MAX_GIT_CONFIG_BYTES) return null;
    content = fs.readFileSync(configPath, "utf8");
  } catch {
    return null;
  }
  let inOrigin = false;
  for (const line of content.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#") || trimmed.startsWith(";")) continue;
    if (trimmed.startsWith("[")) {
      const sec = /^\[\s*([A-Za-z0-9-]+)(?:\s+"([^"]*)")?\s*\](?:\s*(?:[#;].*)?)?$/.exec(trimmed);
      inOrigin = Boolean(sec && sec[1].toLowerCase() === "remote" && sec[2] === "origin");
      continue;
    }
    if (!inOrigin) continue;
    const m = /^url\s*=\s*(.+)$/i.exec(trimmed);
    if (!m) continue;
    const val = parseGitConfigValue(m[1]);
    if (val) return val;
  }
  return null;
}

function resolveWorktreeGitInfo(dir: string, gitPath: string, fallbackName: string): { legacyName: string; configPath: string | null } {
  const m = /^\s*gitdir:\s*(.+?)\s*$/m.exec(fs.readFileSync(gitPath, "utf8"));
  if (!m) return { legacyName: fallbackName, configPath: null };
  const gitDir = path.resolve(dir, m[1].trim());
  const commonPath = path.join(gitDir, "commondir");
  let commonRaw = "";
  try {
    const commonStat = fs.statSync(commonPath);
    if (commonStat.isFile() && commonStat.size <= MAX_GIT_POINTER_BYTES) {
      commonRaw = fs.readFileSync(commonPath, "utf8").trim();
    }
  } catch {
    return { legacyName: fallbackName, configPath: path.join(gitDir, "config") };
  }
  if (!commonRaw) return { legacyName: fallbackName, configPath: path.join(gitDir, "config") };
  const commonDir = path.resolve(gitDir, commonRaw);
  const base = path.basename(commonDir);
  let legacyName = fallbackName;
  if (base === ".git") legacyName = path.basename(path.dirname(commonDir)) || fallbackName;
  else if (base.endsWith(".git") && base.length > 4) legacyName = base.slice(0, -4);
  return { legacyName, configPath: path.join(commonDir, "config") };
}

function inspectGitDirectory(dir: string): { legacyName: string; configPath: string | null } | null {
  const gitPath = path.join(dir, ".git");
  let stat: fs.Stats;
  try {
    stat = fs.statSync(gitPath);
  } catch {
    return null;
  }
  const fallbackName = path.basename(dir);
  if (!stat.isFile()) {
    return { legacyName: fallbackName, configPath: stat.isDirectory() ? path.join(gitPath, "config") : null };
  }
  if (stat.size > MAX_GIT_POINTER_BYTES) {
    return { legacyName: fallbackName, configPath: null };
  }
  try {
    return resolveWorktreeGitInfo(dir, gitPath, fallbackName);
  } catch {
    return { legacyName: fallbackName, configPath: null };
  }
}

export function resolveProjectScope(cwd?: string): ProjectScope {
  if (!cwd) return { projectId: "", projectAliases: [] };
  let dir = path.resolve(cwd);
  for (let depth = 0; depth < MAX_PARENT_WALK; depth += 1) {
    const info = inspectGitDirectory(dir);
    if (info !== null) {
      const originRaw = info.configPath ? readOriginRemoteUrl(info.configPath) : null;
      const canonical = originRaw ? normalizeGitRemoteUrl(originRaw) : null;
      if (canonical) {
        const aliases = info.legacyName && info.legacyName.toLowerCase() !== canonical ? [info.legacyName] : [];
        return { projectId: canonical, projectAliases: aliases };
      }
      return { projectId: info.legacyName, projectAliases: [] };
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return { projectId: path.basename(path.resolve(cwd)), projectAliases: [] };
}

export function resolveProjectId(cwd?: string): string {
  return resolveProjectScope(cwd).projectId;
}
