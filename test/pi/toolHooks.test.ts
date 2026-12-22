// `beforeTool` of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: what a
// gated session's decision lets reach the workspace, asserted on the files. A denied call, a throwing hook, a hook
// whose connection closed before the call and a service stopped while a call waits all leave the file unwritten; the
// gate holds from the session's announcement on, across a Pi process restart and a service restart; an ungated session writes without asking; an
// approval never shows as a dialog. No process is left after the services stop.
import { afterAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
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
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { LIFECYCLE_METHODS } from "../../src/pi/service/lifecycle";
import { TOOL_HOOK_METHODS, type NextCall, type NextCallInput } from "../../src/pi/service/toolHooks";
import { FAKE_PI_MODEL, fakePiNativeCommand, writeFileToolCall } from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
/** How long a waiting call is watched to stay unrun. */
const UNDECIDED_WATCH_MS = 1_000;
const DENIAL: ToolDecision = { allow: false, reason: "denied by the test" };

const root = await mkdtemp(join(tmpdir(), "pi-tool-hooks-"));
const stateDirs: string[] = [];
const openEngines: Engine[] = [];
const openConnections: ServiceClient[] = [];

/** One test's throwaway agent dir, state dir and workspace. */
type Directories = { agentDir: string; stateDir: string; workspace: string };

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

async function newSession(engine: Engine, workspace: string, hooks?: RunHooks): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace, hooks })).id;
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
  "in a gated session an allowed write reaches the workspace file and a denied one does not",
  async () => {
    const directories = await newDirectories();
    const { workspace } = directories;
    const engine = await connect(directories);
    const { calls, beforeTool } = recordingHook(allowedFileOnly);
    const session = await newSession(engine, workspace, { beforeTool });

    const denied = await sendWrite(engine, session, "denied.txt", "never");
    expect(await engine.awaitTurn(denied)).toMatchObject({ status: "completed" });
    const allowed = await sendWrite(engine, session, "allowed.txt", "landed");
    expect(await engine.awaitTurn(allowed)).toMatchObject({ status: "completed" });

    expect(existsSync(join(workspace, "denied.txt"))).toBe(false);
    expect(await readFile(join(workspace, "allowed.txt"), "utf8")).toBe("landed");
    expect(calls).toEqual([
      expect.objectContaining({ session, turn: denied, name: "write", writes: [join(workspace, "denied.txt")] }),
      expect.objectContaining({ session, turn: allowed, name: "write", writes: [join(workspace, "allowed.txt")] }),
    ]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "the writes a hook gets name the file Pi writes: `file://` URL, `~/`, relative and absolute paths",
  async () => {
    const directories = await newDirectories();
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
  "a throwing hook leaves the file unwritten",
  async () => {
    const directories = await newDirectories();
    const engine = await connect(directories);
    const decide = (): never => {
      throw new Error("decide failed");
    };
    const session = await newSession(engine, directories.workspace, { beforeTool: { decide } });

    const turn = await sendWrite(engine, session, "thrown.txt", "never");
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(existsSync(join(directories.workspace, "thrown.txt"))).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a call made after the connection holding the hook closed waits unrun, and ends unrun with its turn",
  async () => {
    const directories = await newDirectories();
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
    const directories = await newDirectories();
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
  "a session created without beforeTool writes without asking",
  async () => {
    const directories = await newDirectories();
    const engine = await connect(directories);
    const session = await newSession(engine, directories.workspace, { onRunEnd: () => ({ action: "done" }) });

    const turn = await sendWrite(engine, session, "ungated.txt", "written");
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(await readFile(join(directories.workspace, "ungated.txt"), "utf8")).toBe("written");
  },
  TURN_TIMEOUT_MS,
);

test(
  "an approval never appears in pendingDialogs",
  async () => {
    const directories = await newDirectories();
    const engine = await connect(directories);
    const heldDecision = Promise.withResolvers<ToolDecision>();
    const decideCalled = Promise.withResolvers<void>();
    const decide = () => {
      decideCalled.resolve();
      return heldDecision.promise;
    };
    const session = await newSession(engine, directories.workspace, { beforeTool: { decide } });

    const turn = await sendWrite(engine, session, "held.txt", "held");
    await decideCalled.promise;
    expect(await engine.pendingDialogs(session)).toEqual([]);
    heldDecision.resolve({ allow: true });
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(await readFile(join(directories.workspace, "held.txt"), "utf8")).toBe("held");
  },
  TURN_TIMEOUT_MS,
);
