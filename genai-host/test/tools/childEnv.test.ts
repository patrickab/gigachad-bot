/**
 * The systemd scope around a tool process or a browser: used only where the user manager can be reached; without it
 * terminals are ended.
 */
import { expect, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inBrowserScope, inUserScope } from "../../src/tools/childEnv";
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

test("a browser's scope lies in the slice the factory counts, limited to 2 cores", () => {
  expect(inBrowserScope(COMMAND, { XDG_RUNTIME_DIR: "/run/user/1000" }, "/usr/bin/systemd-run")).toEqual([
    "/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect",
    "--expand-environment=no", "--slice=factory-browsers.slice", "--property=CPUQuota=200%", "--", ...COMMAND,
  ]);
});

test("a browser command's arguments reach it unchanged, without systemd expanding variables in them", () => {
  const command = ["agent-browser", "fill", "@e1", "${HOME} costs $$5"];
  const scoped = inBrowserScope(command, { XDG_RUNTIME_DIR: "/run/user/1000" }, "/usr/bin/systemd-run");
  const commandStart = scoped.indexOf("--") + 1;
  expect(scoped.slice(0, commandStart)).toContain("--expand-environment=no");
  expect(scoped.slice(commandStart)).toEqual(command);
});

test("a browser command runs as it is without a runtime directory or without systemd", () => {
  expect(inBrowserScope(COMMAND, {}, "/usr/bin/systemd-run")).toEqual(COMMAND);
  expect(inBrowserScope(COMMAND, { XDG_RUNTIME_DIR: "/run/user/1000" }, null)).toEqual(COMMAND);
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
