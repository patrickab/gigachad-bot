// The Pi engine against every conformance suite, on the fake Pi's native mode with throwaway agent and state dirs:
// the suites run through the public entries for the capabilities `pi-bare` declares; a suite of an undeclared one
// skips itself, and the subject's type lets no optional part be left out. The service runs detached, so `closeIdleProcess` reaches it over a connection of its own. The file's
// last test stops the service and proves no process of the file is left.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { cp, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { HarnessId, ModelId, SessionId } from "harness-bridge";
import { runConformance, type ConformanceScenarios, type ConformanceSubject } from "harness-bridge/conformance";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService } from "../../src/pi/client";
import { LIFECYCLE_METHODS } from "../../src/pi/wire/operations";
import {
  askDialog,
  busyUntilAborted,
  callServerTool,
  childProcess,
  FAKE_PI_COMMANDS,
  FAKE_PI_EXTENSION_SCENARIOS,
  FAKE_PI_MODEL,
  failingTurn,
  fakePiNativeCommand,
  fakePiPrompt,
  holdSteer,
  listServerTools,
  loadedDefinition,
  readFileToolCall,
  reasoning,
  reply,
  reportUsage,
  revealInjectedContext,
  revealPrompt,
  revealSteer,
  streamedText,
  toolCall,
  writeFileToolCall,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PGREP_NO_MATCH_EXIT_CODE = 1;

let root: string;
let agentDir: string;
let stateDir: string;
let repository: string;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-conformance-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  repository = join(root, "repository");
  await mkdir(agentDir);
  await createRepository();
  await startQuietService({ agentDir, stateDir });
});

afterAll(async () => {
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function connectEngine() {
  return connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
}

/** Stops the service and starts the next one, quiet as the first: a `connect` would start an ordinary one. */
async function replaceService(): Promise<void> {
  await stopService(stateDir);
  await startQuietService({ agentDir, stateDir });
}

/** The git repository with one initial commit every workspace is a copy of. */
async function createRepository(): Promise<void> {
  await mkdir(repository);
  const git = (...args: string[]) => execFileAsync("git", args, { cwd: repository });
  await git("init", "--quiet", "--template=");
  await git("-c", "user.name=conformance", "-c", "user.email=conformance@invalid", "commit", "--quiet", "--allow-empty", "-m", "initial");
}

/** A fresh git repository with one initial commit, removed with the file's temp root. */
async function createWorkspace(): Promise<string> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  await cp(repository, workspace, { recursive: true });
  return workspace;
}

/** Ends the session's idle Pi process as the service's idle close does. */
async function closeIdleProcess(session: SessionId): Promise<void> {
  const service = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  try {
    await service.call(LIFECYCLE_METHODS.closeIdleProcess, { id: session });
  } finally {
    await service.close();
  }
}

/**
 * Every optional part is required here: a suite skips silently what its subject leaves out, so a part lost by accident
 * must fail the type check.
 */
const PI_SUBJECT: Required<ConformanceSubject> & { scenarios: Required<ConformanceScenarios> } = {
  name: "pi",
  connect: connectEngine,
  stopEngine: replaceService,
  harness: "pi-bare" as HarnessId,
  model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
  workspace: createWorkspace,
  scenarios: {
    slowReply: () => streamedText(["one\n\n", "two\n\n", "three"], { pauseMs: 450 }),
    reasoning: () => fakePiPrompt(reasoning("thinking it over"), streamedText(["done"], { pauseMs: 0 })),
    toolCall: ({ fails = false } = {}) =>
      toolCall({ name: "lookup", input: { query: "x" }, output: fails ? "not found" : "found", isError: fails }),
    writeFile: writeFileToolCall,
    readFile: readFileToolCall,
    fail: () => failingTurn("scripted failure"),
    busy: busyUntilAborted,
    childProcess,
    reportUsage,
    reply,
    loadedDefinition,
    revealPrompt,
    revealInjectedContext,
    revealSteer,
    holdSteer,
    listServerTools,
    callServerTool,
    askDialog,
    ...FAKE_PI_EXTENSION_SCENARIOS,
  },
  toolNames: { read: "read", write: "write", edit: "edit", bash: "bash", grep: "grep", find: "find", ls: "ls" },
  extras: { extensions: [] },
  toolLimit: {
    extras: { extensions: [], codemode: true },
    extrasTool: "codemode",
    mcpToolName: (server, tool) => `mcp__${server}__${tool}`,
  },
  readsPiExtras: true,
  reportsTurnUsage: true,
  commands: FAKE_PI_COMMANDS,
  closeIdleProcess,
};

runConformance(PI_SUBJECT);

test("after the service stops, no process of the file is left", async () => {
  await stopService(stateDir);
  expect(await processesNaming(root)).toEqual([]);
});

/** PIDs whose command line names `directory`. */
async function processesNaming(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
