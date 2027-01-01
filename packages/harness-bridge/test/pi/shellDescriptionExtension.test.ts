import { expect, test } from "bun:test";
import { chmod, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, relative } from "node:path";

import type { AgentDefinition, SessionId } from "harness-bridge";

import { buildPiLaunch } from "../../src/pi/launch";
import shellDescriptionExtension from "../../src/pi/shellDescriptionExtension";

type ToolResult = { content: { text: string }[] };
type RegisteredTool = {
  name: string;
  defaultActive?: boolean;
  parameters: { properties: object; required: string[] };
  execute(callId: string, input: object, signal: undefined, onUpdate: undefined, context: object): Promise<ToolResult>;
};

function contextIn(cwd: string): object {
  return { cwd, sessionManager: { getSessionId: () => "s", getSessionFile: () => undefined } };
}

function linesOf(result: ToolResult): string[] {
  return result.content[0]!.text.trim().split("\n");
}

/** The environment the engine launches the Pi process of a session with these extras in. */
async function launchEnvironment(folder: string, extras: { withholdsSecrets?: boolean }): Promise<Record<string, string>> {
  const setup: AgentDefinition = {
    systemPrompt: "",
    tools: ["bash"],
    mcpServers: [],
    skills: [],
    contextFiles: [],
    extras: { extensions: [], ...extras },
  };
  const launch = await buildPiLaunch({
    sessionId: "session" as SessionId,
    sessionFile: join(folder, "session.jsonl"),
    workspace: folder,
    setup,
    userAgentDir: join(folder, "user-agent"),
    stateDir: join(folder, "state"),
    piCommand: ["pi"],
    extensions: [],
    connectSignedInServer: async (server) => server,
  });
  return launch.env;
}

/** What a command of `bash` finds of each variable, in a Pi process running in `environment` that then sets one more. */
async function foundByCommand(environment: Record<string, string>, folder: string, names: string[]): Promise<string[]> {
  const own = { ...process.env };
  Object.assign(process.env, environment, { SET_IN_PI: "set in pi" });
  try {
    const [bash] = (await registeredWith("builtin")).atStart;
    const command = names.map((name) => `echo "\${${name}-absent}"`).join("; ");
    return linesOf(await bash!.execute("c", { command }, undefined, undefined, contextIn(folder)));
  } finally {
    for (const name of Object.keys(process.env)) if (!(name in own)) delete process.env[name];
  }
}

test("only a withholding session's commands lack what the launch environment holds beyond the allow-list", async () => {
  const folder = await realpath(await mkdtemp(join(tmpdir(), "pi-shell-description-")));
  const madeUp = { MADE_UP_API_KEY: "made-up key", MADE_UP_UNLISTED: "made-up value" };
  Object.assign(process.env, madeUp);
  try {
    const withholding = await launchEnvironment(folder, { withholdsSecrets: true });
    const ordinary = await launchEnvironment(folder, {});
    const names = ["MADE_UP_API_KEY", "MADE_UP_UNLISTED", "HOME", "SET_IN_PI", "HARNESS_BRIDGE_WITHHELD_NAMES"];

    expect(await foundByCommand(withholding, folder, names)).toEqual(["absent", "absent", homedir(), "set in pi", "absent"]);
    expect(await foundByCommand(ordinary, folder, names)).toEqual(["made-up key", "made-up value", homedir(), "set in pi", "absent"]);
    // Bash makes up a PATH when it starts without one; Pi may prepend its bin directory to the handed-on one.
    expect((await foundByCommand(withholding, folder, ["PATH"]))[0]).toContain(withholding.PATH!);
  } finally {
    for (const name of Object.keys(madeUp)) delete process.env[name];
    await rm(folder, { recursive: true, force: true });
  }
});

async function registeredWith(
  source: string,
  settings: object = {},
): Promise<{ atLoad: RegisteredTool[]; atStart: RegisteredTool[] }> {
  const registered: RegisteredTool[] = [];
  let start = async () => {};
  shellDescriptionExtension({
    on: (_event: "session_start", handler: () => Promise<void>) => (start = handler),
    getAllTools: () => [{ name: "bash", sourceInfo: { source } }],
    getSettings: () => settings,
    registerTool: (tool: RegisteredTool) => registered.push(tool),
  } as unknown as Parameters<typeof shellDescriptionExtension>[0]);
  const atLoad = [...registered];
  await start();
  return { atLoad, atStart: registered };
}

test("Pi's bash gains an optional description, asked for first, and is not switched on by it", async () => {
  const [bash] = (await registeredWith("builtin")).atStart;
  expect(bash).toMatchObject({ name: "bash", defaultActive: false, parameters: { required: ["command"] } });
  expect(Object.keys(bash!.parameters.properties)).toEqual(["description", "command", "timeout"]);
});

test("nothing is registered at load, nor over another extension's bash: Pi would exit at startup", async () => {
  expect((await registeredWith("builtin")).atLoad).toEqual([]);
  expect((await registeredWith("local")).atStart).toEqual([]);
});

test("a call runs in its folder with the session's shell and command prefix, asked for anew each time", async () => {
  const folder = await realpath(await mkdtemp(join(tmpdir(), "pi-shell-description-")));
  try {
    const shell = join(folder, "shell");
    await writeFile(shell, '#!/bin/bash\necho "own shell"\nexec /bin/bash "$@"\n');
    await chmod(shell, 0o755);
    const settings: { shellPath?: string; shellCommandPrefix?: string } = {};
    const [bash] = (await registeredWith("builtin", settings)).atStart;
    const run = async () => {
      const input = { description: "Print the marker", command: "echo $MARK; pwd" };
      return linesOf(await bash!.execute("c", input, undefined, undefined, contextIn(folder)));
    };
    expect(await run()).toEqual([folder]);

    settings.shellPath = `~/${relative(homedir(), shell)}`;
    settings.shellCommandPrefix = "MARK=prefix";
    expect(await run()).toEqual(["own shell", "prefix", folder]);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});
