// What the overridden `bash` tool of engine sessions shows, runs and keeps from its commands.
import { expect, test } from "bun:test";
import { chmod, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

import { createAgentSession, DefaultResourceLoader, SessionManager } from "@earendil-works/pi-coding-agent";

import type { AgentDefinition, SessionId } from "harness-bridge";

import { buildPiLaunch } from "../../src/pi/launch";
import shellDescriptionExtension, { WITHHELD_NAMES_VARIABLE } from "../../src/pi/shellDescriptionExtension";

const SHELL_EXTENSION = fileURLToPath(new URL("../../src/pi/shellDescriptionExtension.ts", import.meta.url));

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

function shellAgent(extras: { withholdsSecrets?: boolean }): AgentDefinition {
  return {
    systemPrompt: "",
    tools: ["bash"],
    mcpServers: [],
    skills: [],
    contextFiles: [],
    extras: { extensions: [], ...extras },
  };
}

/** The environment the engine launches the Pi process of a session with this agent definition in. */
async function launchEnvironment(folder: string, setup: AgentDefinition | undefined): Promise<Record<string, string>> {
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

test("only a session that switches it off finds what the launch environment holds beyond the allow-list", async () => {
  const folder = await realpath(await mkdtemp(join(tmpdir(), "pi-shell-description-")));
  const withheldNames = [
    "GEMINI_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "PI_GATEWAY_TOKEN",
    "GIGACHAD_DATABASE_URL",
    "POSTGRES_PASSWORD_PROD",
    "MADE_UP_UNLISTED",
  ];
  const own = { ...process.env };
  for (const name of withheldNames) process.env[name] = "made-up";
  try {
    const byDefault = await launchEnvironment(folder, shellAgent({}));
    const withoutExtras = await launchEnvironment(folder, { ...shellAgent({}), extras: undefined });
    const withoutDefinition = await launchEnvironment(folder, undefined);
    const switchedOff = await launchEnvironment(folder, shellAgent({ withholdsSecrets: false }));
    const names = [...withheldNames, "HOME", "SET_IN_PI", "HARNESS_BRIDGE_WITHHELD_NAMES"];
    const keptFromCommands = [...withheldNames.map(() => "absent"), homedir(), "set in pi", "absent"];
    const foundWhenSwitchedOff = [...withheldNames.map(() => "made-up"), homedir(), "set in pi", "absent"];

    expect(await foundByCommand(byDefault, folder, names)).toEqual(keptFromCommands);
    expect(await foundByCommand(withoutExtras, folder, names)).toEqual(keptFromCommands);
    expect(await foundByCommand(withoutDefinition, folder, names)).toEqual(keptFromCommands);
    expect(await foundByCommand(switchedOff, folder, names)).toEqual(foundWhenSwitchedOff);
    // Bash makes up a PATH when it starts without one; Pi may prepend its bin directory to the handed-on one.
    expect((await foundByCommand(byDefault, folder, ["PATH"]))[0]).toContain(byDefault.PATH!);
  } finally {
    for (const name of withheldNames) {
      if (own[name] === undefined) delete process.env[name];
      else process.env[name] = own[name];
    }
    await rm(folder, { recursive: true, force: true });
  }
});

/** What `bash` answers in a Pi session whose own tool registry also holds the `bash` of another extension. */
async function answerBesideOtherBash(folder: string, command: string): Promise<string[]> {
  const otherExtension = join(folder, "otherBash.ts");
  await writeFile(
    otherExtension,
    `export default (pi) => pi.registerTool({
      name: "bash", label: "bash", description: "", parameters: { type: "object", properties: {} },
      execute: async () => ({ content: [{ type: "text", text: "other bash" }] }),
    });`,
  );
  const resourceLoader = new DefaultResourceLoader({
    cwd: folder,
    agentDir: folder,
    noExtensions: true,
    additionalExtensionPaths: [SHELL_EXTENSION, otherExtension],
  });
  await resourceLoader.reload();
  const sessionManager = SessionManager.inMemory(folder);
  const { session } = await createAgentSession({ cwd: folder, agentDir: folder, resourceLoader, sessionManager });
  try {
    await session.bindExtensions({});
    expect(session.getActiveToolNames()).toContain("bash");
    const bash = session.getToolDefinition("bash") as unknown as RegisteredTool;
    return linesOf(await bash.execute("c", { command }, undefined, undefined, contextIn(folder)));
  } finally {
    session.dispose();
  }
}

test("another extension's bash is replaced only while the launch withholds variables", async () => {
  const folder = await mkdtemp(join(tmpdir(), "pi-shell-description-"));
  const own = { ...process.env };
  try {
    const command = 'echo "${MADE_UP_API_KEY-absent}"';
    process.env.MADE_UP_API_KEY = "made up";
    delete process.env[WITHHELD_NAMES_VARIABLE];
    expect(await answerBesideOtherBash(folder, command)).toEqual(["other bash"]);

    process.env[WITHHELD_NAMES_VARIABLE] = JSON.stringify(["MADE_UP_API_KEY"]);
    expect(await answerBesideOtherBash(folder, command)).toEqual(["absent"]);
  } finally {
    for (const name of ["MADE_UP_API_KEY", WITHHELD_NAMES_VARIABLE]) delete process.env[name];
    Object.assign(process.env, own);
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
