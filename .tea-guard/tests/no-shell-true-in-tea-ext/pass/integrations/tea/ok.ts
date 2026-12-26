import { execFile } from "node:child_process";

export function runSafe(bin: string) {
  execFile(bin, ["status"], { windowsHide: true }, () => {});
}
