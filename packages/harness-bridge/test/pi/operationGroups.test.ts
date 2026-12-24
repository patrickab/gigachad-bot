// The operation group seam of the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs:
// `pi-bare` declares exactly the capabilities of the filled groups, an operation of an unfilled group rejects
// `unsupported` with its capability, a group added as an extra module (`operationGroupModule.ts`) answers its method
// and shows its capability, and a service lacking a group's method is replaced once it is idle.
import { afterAll, afterEach, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type CheckpointId,
  type Engine,
  type HarnessId,
  type ImageId,
  type ModelId,
  type SessionId,
  type TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { PiEngine } from "../../src/pi/engine";
import btw from "../../src/pi/service/btw";
import checkpoints from "../../src/pi/service/checkpoints";
import commands from "../../src/pi/service/commands";
import contextEdits from "../../src/pi/service/contextEdits";
import contextUsage from "../../src/pi/service/contextUsage";
import dialogs from "../../src/pi/service/dialogs";
import fork from "../../src/pi/service/fork";
import images from "../../src/pi/service/images";
import injectedContext from "../../src/pi/service/injectedContext";
import lifecycle from "../../src/pi/service/lifecycle";
import liveProgress from "../../src/pi/service/liveProgress";
import marks from "../../src/pi/service/marks";
import modelSwitch from "../../src/pi/service/modelSwitch";
import { SESSION_METHODS } from "../../src/pi/service/protocol";
import search from "../../src/pi/service/search";
import type { ServiceLaunch } from "../../src/pi/service/server";
import sessionDeletion from "../../src/pi/service/sessionDeletion";
import type { OperationGroup } from "../../src/pi/service/sessionMethods";
import moveSession from "../../src/pi/service/moveSession";
import setAgent from "../../src/pi/service/setAgent";
import structuredOutput from "../../src/pi/service/structuredOutput";
import toolHooks from "../../src/pi/service/toolHooks";
import turnControl from "../../src/pi/service/turnControl";
import usageMeters from "../../src/pi/service/usageMeters";
import { FAKE_PI_MODEL, fakePiNativeCommand } from "../support/fakePi";
import { TEST_GROUP_CAPABILITY, TEST_GROUP_METHOD } from "./operationGroupModule";

const execFileAsync = promisify(execFile);
const GROUP_MODULE = join(import.meta.dir, "operationGroupModule.ts");
const BUSY_MODULE = join(import.meta.dir, "serviceCoreModule.ts");
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const BUILT_IN_GROUPS: OperationGroup[] = [
  turnControl,
  liveProgress,
  dialogs,
  commands,
  modelSwitch,
  contextUsage,
  contextEdits,
  injectedContext,
  setAgent,
  moveSession,
  images,
  lifecycle,
  marks,
  search,
  checkpoints,
  fork,
  sessionDeletion,
  usageMeters,
  structuredOutput,
  btw,
  toolHooks,
];

const root = await mkdtemp(join(tmpdir(), "pi-operation-groups-"));
const workspace = join(root, "workspace");
await mkdir(workspace);
const stateDirs: string[] = [];
const openEngines: Engine[] = [];
const openConnections: ServiceClient[] = [];

/** A throwaway agent dir and state dir of one test. */
type Directories = { agentDir: string; stateDir: string };

async function newDirectories(): Promise<Directories> {
  const caseDirectory = join(root, `case-${stateDirs.length + 1}`);
  const directories = { agentDir: join(caseDirectory, "agent"), stateDir: join(caseDirectory, "state") };
  await mkdir(directories.agentDir, { recursive: true });
  stateDirs.push(directories.stateDir);
  return directories;
}

async function connectEngine(): Promise<Engine> {
  const engine = await connectPi({ ...(await newDirectories()), piCommand: fakePiNativeCommand() });
  openEngines.push(engine);
  return engine;
}

async function connect(launch: ServiceLaunch): Promise<ServiceClient> {
  const connection = await connectService(launch);
  openConnections.push(connection);
  return connection;
}

function launchWith(directories: Directories, extraModules: string[]): ServiceLaunch {
  return { ...directories, piCommand: fakePiNativeCommand(), extraModules };
}

async function piBareCapabilities(engine: Engine): Promise<Capability[]> {
  const piBare = (await engine.harnesses()).find((harness) => harness.id === PI_BARE);
  if (piBare === undefined) throw new Error("The Pi engine offers no pi-bare harness");
  return [...piBare.capabilities].sort();
}

async function rejection(promise: Promise<unknown>): Promise<EngineError> {
  const error = await promise.then(
    () => null,
    (reason: unknown) => reason,
  );
  if (!(error instanceof EngineError)) throw new Error(`Expected an EngineError, got ${String(error)}`);
  return error;
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

afterEach(async () => {
  await Promise.all(openEngines.splice(0).map((engine) => engine.close()));
  await Promise.all(openConnections.splice(0).map((connection) => connection.close()));
  await Promise.all(stateDirs.map((stateDir) => stopService(stateDir)));
});

afterAll(async () => {
  expect(await processesUnder(root)).toEqual([]);
  await rm(root, { recursive: true, force: true });
});

test("pi-bare declares exactly the capabilities of the filled groups, on the service and the client", async () => {
  const engine = await connectEngine();
  const declared = [...new Set(BUILT_IN_GROUPS.flatMap((group) => group.capabilities))].sort();

  expect(await piBareCapabilities(engine)).toEqual(declared);
  expect([...engine.capabilities].sort()).toEqual(declared);
});

test("an operation of an unfilled group rejects unsupported with its capability", async () => {
  const engine = await connectEngine();
  const id = (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
  const imageMessage = { message: [{ type: "image" as const, mimeType: "image/png", data: new Uint8Array([1]) }] };
  const schemaMessage = { message: [{ type: "text" as const, text: "hello" }], outputSchema: { type: "object" } };
  const injection = { text: "done", summary: "done", outcome: "info" as const, source: { kind: "consumer" as const, name: "test" }, react: true };
  const operations: { group: OperationGroup; capability: Capability; call: (session: SessionId) => Promise<unknown> }[] = [
    { group: dialogs, capability: "dialogs", call: (session) => engine.pendingDialogs(session) },
    { group: dialogs, capability: "dialogs", call: () => engine.answerDialog("request", { cancelled: true }) },
    { group: commands, capability: "commands", call: (session) => engine.commands(session) },
    { group: commands, capability: "commands", call: (session) => engine.runCommand(session, { name: "compact" }) },
    { group: modelSwitch, capability: "modelSwitch", call: (session) => engine.setModel(session, { model: MODEL }) },
    { group: contextUsage, capability: "contextUsage", call: (session) => engine.contextUsage(session) },
    { group: contextUsage, capability: "contextUsage", call: (session) => engine.contextBreakdown(session) },
    { group: injectedContext, capability: "injectContext", call: (session) => engine.injectContext(session, injection) },
    { group: images, capability: "images", call: () => engine.image("image" as ImageId) },
    { group: images, capability: "images", call: (session) => engine.send(session, imageMessage) },
    { group: marks, capability: "archive", call: (session) => engine.archive(session, true) },
    { group: marks, capability: "pin", call: (session) => engine.pin(session, true) },
    { group: search, capability: "search", call: () => engine.search("hello") },
    { group: checkpoints, capability: "checkpoints", call: (session) => engine.checkpoints(session) },
    { group: checkpoints, capability: "checkpoints", call: (session) => engine.rewind(session, "checkpoint" as CheckpointId) },
    { group: checkpoints, capability: "checkpoints", call: (session) => engine.removeTurn(session, "turn" as TurnId) },
    { group: fork, capability: "fork", call: (session) => engine.fork(session) },
    { group: sessionDeletion, capability: "delete", call: (session) => engine.deleteSession(session) },
    { group: usageMeters, capability: "usage", call: () => engine.usage(PI_BARE) },
    { group: btw, capability: "btw", call: (session) => engine.btw(session, { message: [{ type: "text", text: "hello" }] }) },
    { group: btw, capability: "handoff", call: (session) => engine.handoff(session, { schema: { type: "object" } }) },
    { group: structuredOutput, capability: "structuredOutput", call: (session) => engine.send(session, schemaMessage) },
  ];
  const unfilled = operations.filter((operation) => !operation.group.capabilities.includes(operation.capability));

  for (const operation of unfilled) {
    const error = await rejection(operation.call(id));
    expect({ code: error.code, capability: error.capability }).toEqual({ code: "unsupported", capability: operation.capability });
  }
  if (setAgent.methods.length === 0) expect((await rejection(engine.setAgent(id, AGENT))).code).toBe("unavailable");
});

test("a group added as an extra module answers its method and shows its capability", async () => {
  const connection = await connect(launchWith(await newDirectories(), [GROUP_MODULE]));
  const engine = new PiEngine(connection);
  await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });

  expect(await connection.call<number>(TEST_GROUP_METHOD)).toBe(1);
  expect(await piBareCapabilities(engine)).toContain(TEST_GROUP_CAPABILITY);
  expect(engine.capabilities.has(TEST_GROUP_CAPABILITY)).toBe(false);
});

test("a service lacking a group's method is used while busy and replaced once idle", async () => {
  const directories = await newDirectories();
  const older = await connect(launchWith(directories, [BUSY_MODULE]));
  await older.call("test.setBusy", { busy: true });
  const newer = await connect(launchWith(directories, [BUSY_MODULE, GROUP_MODULE]));

  const whileBusy = await rejection(newer.call(TEST_GROUP_METHOD));
  const builtWhileBusy = await newer.call(SESSION_METHODS.list, {});
  const serviceWhileBusy = newer.service.pid;
  await newer.call("test.setBusy", { busy: false });
  const onceIdle = await newer.call<number>(TEST_GROUP_METHOD);

  expect(whileBusy.code).toBe("outdated");
  expect(builtWhileBusy).toEqual({ items: [], nextCursor: null });
  expect(serviceWhileBusy).toBe(older.service.pid);
  expect(onceIdle).toBe(0);
  expect(newer.service.pid).not.toBe(older.service.pid);
  expect(newer.service.protocolVersion).toBe(older.service.protocolVersion);
  expect(isProcessAlive(older.service.pid)).toBe(false);
});
