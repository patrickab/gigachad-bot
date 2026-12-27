// The operation group seam of the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs:
// `pi-bare`, the only harness, declares exactly the capabilities written out here, a group added as an extra module
// (`operationGroupModule.ts`) answers its method and shows its capability, and a service lacking a group's method is
// replaced once it is idle.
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
  type Engine,
  type HarnessId,
  type ModelId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { PiEngine } from "../../src/pi/engine";
import { SESSION_METHODS } from "../../src/pi/wire/operations";
import type { ServiceLaunch } from "../../src/pi/wire/serviceLaunch";
import { FAKE_PI_MODEL, fakePiNativeCommand } from "../support/fakePi";
import { TEST_GROUP_CAPABILITY, TEST_GROUP_METHOD } from "./operationGroupModule";
import { TEST_METHODS } from "./serviceCoreModule";

const execFileAsync = promisify(execFile);
const GROUP_MODULE = join(import.meta.dir, "operationGroupModule.ts");
const BUSY_MODULE = join(import.meta.dir, "serviceCoreModule.ts");
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
/**
 * Written out instead of read from the groups: the conformance suites skip silently what a harness does not declare, so
 * a capability lost by accident shows only here.
 */
const PI_BARE_CAPABILITIES: Capability[] = [
  "archive",
  "btw",
  "checkpoints",
  "commands",
  "contextFold",
  "contextPrune",
  "contextUsage",
  "delete",
  "dialogs",
  "fork",
  "handoff",
  "idleContext",
  "images",
  "injectContext",
  "liveProgress",
  "modelRequests",
  "modelSwitch",
  "pin",
  "queue",
  "rename",
  "resourceUsage",
  "search",
  "statusItems",
  "steer",
  "stepHooks",
  "structuredOutput",
  "toolHooks",
  "toolLimit",
  "visibility",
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

test("pi-bare is the only harness and declares exactly the written-out capabilities, on the service and the client", async () => {
  const engine = await connectEngine();

  expect((await engine.harnesses()).map((harness) => harness.id)).toEqual([PI_BARE]);
  expect(await piBareCapabilities(engine)).toEqual(PI_BARE_CAPABILITIES);
  expect([...engine.capabilities].sort()).toEqual(PI_BARE_CAPABILITIES);
});

test("a group added as an extra module answers its method and shows its capability", async () => {
  const connection = await connect(launchWith(await newDirectories(), [GROUP_MODULE]));
  const engine = new PiEngine(connection);
  await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });

  expect(await connection.call(TEST_GROUP_METHOD, null)).toBe(1);
  expect(await piBareCapabilities(engine)).toContain(TEST_GROUP_CAPABILITY);
  expect(engine.capabilities.has(TEST_GROUP_CAPABILITY)).toBe(false);
});

test("a service lacking a group's method is used while busy and replaced once idle", async () => {
  const directories = await newDirectories();
  const older = await connect(launchWith(directories, [BUSY_MODULE]));
  await older.call(TEST_METHODS.setBusy, { busy: true });
  const newer = await connect(launchWith(directories, [BUSY_MODULE, GROUP_MODULE]));

  const whileBusy = await rejection(newer.call(TEST_GROUP_METHOD, null));
  const builtWhileBusy = await newer.call(SESSION_METHODS.list, {});
  const serviceWhileBusy = newer.service.pid;
  await newer.call(TEST_METHODS.setBusy, { busy: false });
  const onceIdle = await newer.call(TEST_GROUP_METHOD, null);

  expect(whileBusy.code).toBe("outdated");
  expect(builtWhileBusy).toEqual({ items: [], nextCursor: null });
  expect(serviceWhileBusy).toBe(older.service.pid);
  expect(onceIdle).toBe(0);
  expect(newer.service.pid).not.toBe(older.service.pid);
  expect(newer.service.protocolVersion).toBe(older.service.protocolVersion);
  expect(isProcessAlive(older.service.pid)).toBe(false);
});
