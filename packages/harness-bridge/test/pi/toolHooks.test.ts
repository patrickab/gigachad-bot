// `beforeTool` of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: what a
// gated session's decision lets reach the workspace, asserted on the files; an allowance with `input` runs the tool
// with it. A hook whose connection closed before the
// call and a service stopped while a call waits leave the file unwritten; the gate holds from the session's
// announcement on, across a Pi process restart and a service restart. A plain allow, denial and throwing hook, and
// that an approval shows as no dialog, are the conformance kit's (`src/conformance/runHooks.ts`); an ungated session
// writing without asking is checked in `runHooks.test.ts`. With codemode on, each call of a script is put
// to the hook on its own under the script's call, and a script reaches the definition's MCP tools but no built-in
// the definition leaves out. A gated session starts with the extensions its service started with, also when a deploy
// changed their source files since. No process is left after the services stop.
import { afterAll, expect, test } from "bun:test";
import { execFile, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  Engine,
  HarnessId,
  ModelId,
  RunHooks,
  SessionId,
  ToolCallRequest,
  ToolDecision,
  TranscriptItem,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { LIFECYCLE_METHODS } from "../../src/pi/service/lifecycle";
import { TOOL_HOOK_METHODS, type NextCall, type NextCallInput } from "../../src/pi/service/toolHooks";
import {
  codemodeToolCall,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  writeFileToolCall,
  type CodemodeNestedCall,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
/** How long a waiting call is watched to stay unrun. */
const UNDECIDED_WATCH_MS = 1_000;
const DENIAL: ToolDecision = { allow: false, reason: "denied by the test" };
const CODEMODE_AGENT: AgentDefinition = { ...AGENT, tools: ["write"], extras: { extensions: [], codemode: true } };

type ToolResultItem = Extract<TranscriptItem, { type: "tool_result" }>;

const root = await mkdtemp(join(tmpdir(), "pi-tool-hooks-"));
const stateDirs: string[] = [];
const openEngines: Engine[] = [];
const openConnections: ServiceClient[] = [];

/** One test's throwaway agent dir, state dir and workspace. */
type Directories = { agentDir: string; stateDir: string; workspace: string };

const sharedDirectories = await newDirectories();
await startQuietService(sharedDirectories);

async function newDirectories(): Promise<Directories> {
  const caseDirectory = join(root, `case-${stateDirs.length + 1}`);
  const directories = {
    agentDir: join(caseDirectory, "agent"),
    stateDir: join(caseDirectory, "state"),
    workspace: join(caseDirectory, "workspace"),
  };
  await mkdir(directories.agentDir, { recursive: true });
  await mkdir(directories.workspace);
  stateDirs.push(directories.stateDir);
  return directories;
}

/** The directories of a test that leaves its service running: one service for all of them, a workspace of its own. */
async function directoriesOnSharedService(): Promise<Directories> {
  return { ...sharedDirectories, workspace: await mkdtemp(join(root, "workspace-")) };
}

async function connect({ agentDir, stateDir }: Directories): Promise<Engine> {
  const engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  openEngines.push(engine);
  return engine;
}

async function connectToService({ agentDir, stateDir }: Directories): Promise<ServiceClient> {
  const connection = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  openConnections.push(connection);
  return connection;
}

afterAll(async () => {
  await Promise.all(openEngines.map((engine) => engine.close()));
  await Promise.all(openConnections.map((connection) => connection.close()));
  await Promise.all(stateDirs.map((stateDir) => stopService(stateDir)));
  expect(await processesUnder(root)).toEqual([]);
  await rm(root, { recursive: true, force: true });
});

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

async function newSession(engine: Engine, workspace: string, hooks?: RunHooks, agent = AGENT): Promise<SessionId> {
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace, hooks })).id;
}

test(
  "a tool runs with the replaced input",
  async () => {
    const directories = await directoriesOnSharedService();
    const engine = await connect(directories);
    const replaced = { path: "replaced.txt", content: "from the hook" };
    const { beforeTool } = recordingHook(() => ({ allow: true, input: replaced }));
    const session = await newSession(engine, directories.workspace, { beforeTool });

    const turn = await sendWrite(engine, session, "original.txt", "from the model");
    expect((await engine.awaitTurn(turn)).status).toBe("completed");

    expect(await readFile(join(directories.workspace, replaced.path), "utf8")).toBe(replaced.content);
    expect(existsSync(join(directories.workspace, "original.txt"))).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

function sendScript(engine: Engine, session: SessionId, calls: CodemodeNestedCall[]): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text: codemodeToolCall({ calls }) }] });
}

/** The `tool_result` of the turn's codemode call: the script's own result. */
async function scriptResultOf(engine: Engine, session: SessionId, turn: TurnId): Promise<ToolResultItem> {
  const { items } = await engine.transcript(session);
  const scriptCall = items.find((item) => item.turn === turn && item.type === "tool_call" && item.name === "codemode");
  if (scriptCall?.type !== "tool_call") throw new Error(`Turn ${turn} holds no codemode call`);
  const result = items.find((item) => item.type === "tool_result" && item.callId === scriptCall.callId);
  if (result?.type !== "tool_result") throw new Error(`The codemode call of turn ${turn} has no result`);
  return result;
}

/** Allows the codemode call itself and decides each call of its script with `decideNested`. */
function nestedCallsDecidedBy(decideNested: (call: ToolCallRequest) => ToolDecision) {
  return recordingHook((call) => (call.name === "codemode" ? { allow: true } : decideNested(call)));
}

/** An HTTP MCP server with one tool `echo` that records the inputs of its calls. */
function startEchoMcpServer() {
  const receivedInputs: unknown[] = [];
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch: async (request) => {
      const message = (await request.json()) as { id?: string; method: string; params?: { arguments?: unknown } };
      const isNotification = message.id === undefined;
      if (isNotification) return new Response(null, { status: 202 });
      if (message.method === "tools/call") receivedInputs.push(message.params?.arguments);
      const result =
        message.method === "initialize"
          ? { protocolVersion: "2025-06-18", capabilities: { tools: {} }, serverInfo: { name: "echo", version: "0.0.0" } }
          : { content: [{ type: "text", text: "echoed" }] };
      return Response.json({ jsonrpc: "2.0", id: message.id, result });
    },
  });
  return { url: server.url.href, receivedInputs, stop: () => server.stop(true) };
}

function sendWrite(engine: Engine, session: SessionId, path: string, content: string): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text: writeFileToolCall(path, content) }] });
}

/** A `beforeTool` that records every call and answers each with `decisionOf` its call. */
function recordingHook(decisionOf: (call: ToolCallRequest) => ToolDecision | Promise<ToolDecision>) {
  const calls: ToolCallRequest[] = [];
  const beforeTool: NonNullable<RunHooks["beforeTool"]> = {
    decide: (call) => {
      calls.push(call);
      return decisionOf(call);
    },
  };
  return { calls, beforeTool };
}

/** Allows writes to `allowed.txt` only. */
function allowedFileOnly(call: ToolCallRequest): ToolDecision {
  const isAllowedFile = Array.isArray(call.writes) && call.writes.every((path) => path.endsWith("allowed.txt"));
  return isAllowedFile ? { allow: true } : DENIAL;
}

/** The session's oldest call waiting for a decision, read from the service without deciding it. */
async function waitingCall(directories: Directories, session: SessionId): Promise<ToolCallRequest> {
  const connection = await connectToService(directories);
  const query: NextCallInput = { id: session, deciding: [] };
  while (true) {
    const waiting = await connection.call<NextCall>(TOOL_HOOK_METHODS.nextCall, query);
    if (waiting !== null) return waiting.call;
  }
}

async function closeIdleProcess(directories: Directories, session: SessionId): Promise<void> {
  const connection = await connectToService(directories);
  await connection.call(LIFECYCLE_METHODS.closeIdleProcess, { id: session });
}

test(
  "the writes a hook gets name the file Pi writes: `file://` URL, `~/`, relative and absolute paths",
  async () => {
    const directories = await directoriesOnSharedService();
    const { workspace } = directories;
    const engine = await connect(directories);
    const { calls, beforeTool } = recordingHook(() => DENIAL);
    const session = await newSession(engine, workspace, { beforeTool });
    const absolute = join(workspace, "sub", "abs.txt");
    const pathsAndFiles: [string, string][] = [
      [`file://${join(workspace, "url.txt")}`, join(workspace, "url.txt")],
      ["~/tilde.txt", join(homedir(), "tilde.txt")],
      ["rel/relative.txt", join(workspace, "rel", "relative.txt")],
      [absolute, absolute],
      ["@at.txt", join(workspace, "@at.txt")],
    ];

    for (const [path] of pathsAndFiles) {
      const turn = await sendWrite(engine, session, path, "never");
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    }

    expect(calls.map((call) => call.writes)).toEqual(pathsAndFiles.map(([, file]) => [file]));
  },
  TURN_TIMEOUT_MS * 2,
);

test(
  "a gated session completes its turn on a service whose extension source files changed since it started",
  async () => {
    const directories = await newDirectories();
    const { agentDir, stateDir, workspace } = directories;
    const packageRoot = join(import.meta.dir, "..", "..");
    const deployedPackage = join(root, "deployed-package");
    await mkdir(deployedPackage);
    await cp(join(packageRoot, "src"), join(deployedPackage, "src"), { recursive: true });
    await cp(join(packageRoot, "package.json"), join(deployedPackage, "package.json"));
    await symlink(join(packageRoot, "..", "..", "node_modules"), join(deployedPackage, "node_modules"));
    const launch = { agentDir, stateDir, piCommand: fakePiNativeCommand() };
    const serviceEntry = join(deployedPackage, "src", "pi", "service", "main.ts");
    const service = spawn(process.execPath, [serviceEntry, JSON.stringify(launch)], { stdio: "ignore" });
    const connection = await connectService(launch, { waitMs: TURN_TIMEOUT_MS / 2 });
    openConnections.push(connection);
    expect(connection.service.pid).toBe(service.pid!);

    for (const extension of ["piExtension.ts", "toolHookExtension.ts"]) {
      await writeFile(join(deployedPackage, "src", "pi", extension), 'throw new Error("changed by a deploy");');
    }
    const engine = await connect(directories);
    const { calls, beforeTool } = recordingHook(() => ({ allow: true }));
    const session = await newSession(engine, workspace, { beforeTool });
    const turn = await sendWrite(engine, session, "after-deploy.txt", "written");

    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    expect(calls.map((call) => call.name)).toEqual(["write"]);
    expect(await readFile(join(workspace, "after-deploy.txt"), "utf8")).toBe("written");
  },
  TURN_TIMEOUT_MS,
);

test(
  "a turn another connection sends as soon as the session is announced is gated already",
  async () => {
    const directories = await newDirectories();
    const creator = await connect(directories);
    const other = await connect(directories);
    const announcements = other.events({ all: true })[Symbol.asyncIterator]();
    const workspace = directories.workspace;

    const creation = newSession(creator, workspace, { beforeTool: { decide: () => DENIAL } });
    const announced = await announcements.next();
    if (announced.done || announced.value.type !== "session.updated") throw new Error("Expected the new session's announcement");
    const turn = await sendWrite(other, announced.value.session, "raced.txt", "never");
    await announcements.return?.();
    expect(await creation).toBe(announced.value.session);
    expect(await other.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(existsSync(join(workspace, "raced.txt"))).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a call made after the connection holding the hook closed waits unrun, and ends unrun with its turn",
  async () => {
    const directories = await directoriesOnSharedService();
    const creator = await connect(directories);
    const session = await newSession(creator, directories.workspace, { beforeTool: { decide: () => ({ allow: true }) } });
    await creator.close();
    const engine = await connect(directories);

    const turn = await sendWrite(engine, session, "orphaned.txt", "never");
    expect(await waitingCall(directories, session)).toMatchObject({ session, turn, name: "write" });
    await Bun.sleep(UNDECIDED_WATCH_MS);
    expect(existsSync(join(directories.workspace, "orphaned.txt"))).toBe(false);

    await engine.interrupt(session);
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "interrupted" });
    expect(existsSync(join(directories.workspace, "orphaned.txt"))).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a session stays gated after its Pi process was restarted",
  async () => {
    const directories = await directoriesOnSharedService();
    const engine = await connect(directories);
    const { calls, beforeTool } = recordingHook(allowedFileOnly);
    const session = await newSession(engine, directories.workspace, { beforeTool });
    const first = await sendWrite(engine, session, "allowed.txt", "first process");
    await engine.awaitTurn(first);

    await closeIdleProcess(directories, session);
    const afterRestart = await sendWrite(engine, session, "restarted.txt", "never");
    expect(await engine.awaitTurn(afterRestart)).toMatchObject({ status: "completed" });

    expect(existsSync(join(directories.workspace, "restarted.txt"))).toBe(false);
    expect(calls.map((call) => call.turn)).toEqual([first, afterRestart]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a service stopped while a call waits leaves the file unwritten, and the restarted service keeps the gate",
  async () => {
    const directories = await newDirectories();
    const holder = await connect(directories);
    const heldDecision = Promise.withResolvers<ToolDecision>();
    const held = recordingHook(() => heldDecision.promise);
    const session = await newSession(holder, directories.workspace, { beforeTool: held.beforeTool });

    await sendWrite(holder, session, "stopped.txt", "never");
    await waitingCall(directories, session);
    await stopService(directories.stateDir);
    heldDecision.resolve({ allow: true });
    expect(existsSync(join(directories.workspace, "stopped.txt"))).toBe(false);
    await holder.close();

    const engine = await connect(directories);
    const { calls, beforeTool } = recordingHook(allowedFileOnly);
    await engine.attachHooks(session, { beforeTool });
    const turn = await sendWrite(engine, session, "allowed.txt", "after the restart");
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(calls).toEqual([expect.objectContaining({ session, turn })]);
    expect(await readFile(join(directories.workspace, "allowed.txt"), "utf8")).toBe("after the restart");
    expect(existsSync(join(directories.workspace, "stopped.txt"))).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

test(
  "each call of a codemode script is put to the hook under the script's call: an allowed write lands, a denied one does not and fails the script",
  async () => {
    const directories = await directoriesOnSharedService();
    const { workspace } = directories;
    const engine = await connect(directories);
    const { calls, beforeTool } = nestedCallsDecidedBy(allowedFileOnly);
    const session = await newSession(engine, workspace, { beforeTool }, CODEMODE_AGENT);

    const turn = await sendScript(engine, session, [
      { kind: "writeFile", path: "allowed.txt", content: "landed" },
      { kind: "writeFile", path: "denied.txt", content: "never" },
    ]);
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(await readFile(join(workspace, "allowed.txt"), "utf8")).toBe("landed");
    expect(existsSync(join(workspace, "denied.txt"))).toBe(false);
    const scriptResult = await scriptResultOf(engine, session, turn);
    expect(scriptResult.isError).toBe(true);
    expect(scriptResult.output).toContain(DENIAL.reason);
    const [scriptCall, ...nestedCalls] = calls;
    expect(scriptCall).toMatchObject({ session, turn, callId: scriptResult.callId, name: "codemode", writes: [] });
    expect(scriptCall).not.toHaveProperty("parentCallId");
    expect(nestedCalls).toEqual([
      expect.objectContaining({ turn, parentCallId: scriptCall!.callId, name: "write", writes: [join(workspace, "allowed.txt")] }),
      expect.objectContaining({ turn, parentCallId: scriptCall!.callId, name: "write", writes: [join(workspace, "denied.txt")] }),
    ]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a script's write whose hook throws does not run and fails the script",
  async () => {
    const directories = await directoriesOnSharedService();
    const engine = await connect(directories);
    const { beforeTool } = nestedCallsDecidedBy(() => {
      throw new Error("decide failed");
    });
    const session = await newSession(engine, directories.workspace, { beforeTool }, CODEMODE_AGENT);

    const turn = await sendScript(engine, session, [{ kind: "writeFile", path: "thrown.txt", content: "never" }]);
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(existsSync(join(directories.workspace, "thrown.txt"))).toBe(false);
    expect(await scriptResultOf(engine, session, turn)).toMatchObject({ isError: true });
  },
  TURN_TIMEOUT_MS,
);

test(
  "a script reaches the definition's MCP tool, and a built-in the definition leaves out fails it without writing",
  async () => {
    const directories = await directoriesOnSharedService();
    const engine = await connect(directories);
    const echoServer = startEchoMcpServer();
    try {
      const agent: AgentDefinition = {
        ...CODEMODE_AGENT,
        tools: ["read"],
        mcpServers: [{ name: "kit", url: echoServer.url }],
      };
      const session = await newSession(engine, directories.workspace, undefined, agent);

      const turn = await sendScript(engine, session, [
        { kind: "callServerTool", server: "kit", tool: "echo", input: { word: "hi" } },
        { kind: "writeFile", path: "left-out.txt", content: "never" },
      ]);
      expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

      expect(echoServer.receivedInputs).toEqual([{ word: "hi" }]);
      expect(existsSync(join(directories.workspace, "left-out.txt"))).toBe(false);
      expect(await scriptResultOf(engine, session, turn)).toMatchObject({ isError: true });
    } finally {
      await echoServer.stop();
    }
  },
  TURN_TIMEOUT_MS,
);
