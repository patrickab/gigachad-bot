// What tests of Pi processes in systemd units share: whether a user service manager runs, commands to it, and whether
// a process runs. Tests that need the manager are skipped without one.
import { readFileSync } from "node:fs";

export const RUNTIME_DIRECTORY = `/run/user/${process.getuid?.()}`;

export const hasUserManager =
  Bun.which("systemctl") !== null &&
  Bun.which("systemd-run") !== null &&
  run(["systemctl", "--user", "show-environment"]).success;

export const skipReason = hasUserManager ? "" : " (skipped: no systemd user service manager runs)";

/** Runs `command` so that it reaches the user's service manager, also without a login session's environment. */
export function run(command: string[]): { success: boolean; output: string; error: string } {
  const env = { ...process.env, XDG_RUNTIME_DIR: RUNTIME_DIRECTORY };
  const { success, stdout, stderr } = Bun.spawnSync(command, { env });
  return { success, output: stdout.toString(), error: stderr.toString() };
}

/** Whether `pid` runs: a zombie does not. */
export function isAlive(pid: number): boolean {
  try {
    return !/\) Z /.test(readFileSync(`/proc/${pid}/stat`, "utf8"));
  } catch {
    return false;
  }
}
