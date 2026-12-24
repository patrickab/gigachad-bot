/** The systemd scope around a tool process: used only where the user manager can be reached; without it terminals are ended. */
import { expect, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inUserScope } from "../../src/tools/childEnv";
import { endTerminals } from "../../src/tools/process";

const COMMAND = ["agent-browser", "--version"];

test("a command runs in its own user scope where the user manager is reachable", () => {
  expect(inUserScope(COMMAND, { XDG_RUNTIME_DIR: "/run/user/1000" }, "/usr/bin/systemd-run")).toEqual([
    "/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", ...COMMAND,
  ]);
});

test("a command runs as it is without a runtime directory, as in a preview, or without systemd", () => {
  expect(inUserScope(COMMAND, {}, "/usr/bin/systemd-run")).toEqual(COMMAND);
  expect(inUserScope(COMMAND, { XDG_RUNTIME_DIR: "/run/user/1000" }, null)).toEqual(COMMAND);
});

test("endTerminals ends the tmux server of its socket; none running is fine", async () => {
  const directory = mkdtempSync(join(tmpdir(), "end-terminals-"));
  const socket = join(directory, "tmux.sock");
  try {
    execFileSync("tmux", ["-S", socket, "new-session", "-d", "sleep 60"]);
    await endTerminals(socket);
    expect(spawnSync("tmux", ["-S", socket, "has-session"]).status).not.toBe(0);
    await endTerminals(socket);
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});
