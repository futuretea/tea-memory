export interface ContextMessageLike {
  role?: string;
  customType?: string;
  content?: unknown;
  timestamp?: number;
  stopReason?: string;
  display?: boolean;
  details?: Record<string, unknown>;
}

export interface ExtensionContextLike {
  cwd?: string;
  ui?: { notify?: (message: string, level?: "info" | "warning" | "error") => void };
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

export interface ProjectScope {
  projectId: string;
  projectAliases: string[];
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

export interface ResolveBinaryOptions {
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  arch?: string;
  resolvePkg?: (specifier: string) => string;
}

export interface SupportedTarget {
  readonly os: "darwin" | "linux";
  readonly cpu: "arm64" | "x64";
  readonly pkg: string;
  readonly goos: "darwin" | "linux";
  readonly goarch: "arm64" | "amd64";
}

export const PACKAGE_VERSION: string;
export const SUPPORTED_TARGETS: readonly SupportedTarget[];

export function resolveBinaryPath(opts?: ResolveBinaryOptions): string | null;
export function resolveDataDir(env?: NodeJS.ProcessEnv): string;
export function normalizeGitRemoteUrl(raw: string): string | null;
export function resolveProjectScope(cwd?: string): ProjectScope;
export function resolveProjectId(cwd?: string): string;
export function resolveRecallTimeoutMs(dataDir: string, env?: NodeJS.ProcessEnv, explicitTimeoutMs?: number): number;
export function extractText(content: unknown): string;
export function isMemoryInitialized(dataDir: string): boolean;
export function isOlderDaemonVersion(runningVersion: string | undefined, expectedVersion: string | undefined): boolean;
export function registerTeaMemoryExtension(pi: ExtensionAPILike, envOrOpts?: NodeJS.ProcessEnv | TeaMemoryExtensionOptions): void;

export default registerTeaMemoryExtension;
