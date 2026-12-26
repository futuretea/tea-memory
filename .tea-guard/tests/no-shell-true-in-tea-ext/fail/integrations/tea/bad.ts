import { execFile } from "node:child_process";

export function runUnsafe(bin: string) {
  execFile(bin, ["status"], { shell: true }, () => {});
}
