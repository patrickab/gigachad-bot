// Tests the environment of terminal processes, the systemd scopes around tool processes and browsers, and the end of the terminal server.
import { expect, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import { join } from "node:path";
import { commandEnvironment, inBrowserScope, inUserScope } from "../../src/tools/childEnv";
import { endTerminals } from "../../src/tools/process";
import { temporaryFolder } from "../support/fixtures";

const COMMAND = ["agent-browser", "--version"];

test("a terminal process finds what an agent's shell finds, but no secret and none of genai-host's own settings", () => {
  const buildSettings = { PATH: "/usr/bin", CARGO_HOME: "/cargo", RUSTUP_TOOLCHAIN: "stable", DISPLAY: ":0", GIGACHAD_STORE: "/store" };
  const withheld = {
    GIGACHAD_TOOLS_TOKEN: "made-up",
    OPENAI_API_KEY: "made-up",
    UNLISTED: "made-up",
    GENAI_HOST_PORT: "8301",
    GIGACHAD_TOOLS_PORT: "8321",
    GIGACHAD_BACKEND_URL: "http://127.0.0.1:8002",
    GIGACHAD_TOOLS_STATE_DIR: "/state",
    GIGACHAD_DEPS_SYNCED: "1",
  };

  expect(commandEnvironment({ ...buildSettings, ...withheld })).toEqual({ ...buildSettings, PI_SKIP_VERSION_CHECK: "1" });
});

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
  const directory = temporaryFolder();
  const socket = join(directory, "tmux.sock");
  execFileSync("tmux", ["-S", socket, "new-session", "-d", "sleep 60"]);
  await endTerminals(socket);
  expect(spawnSync("tmux", ["-S", socket, "has-session"]).status).not.toBe(0);
  await endTerminals(socket);
});
