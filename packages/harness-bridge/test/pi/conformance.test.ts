// Runs the conformance suites on the Pi engine with the fake Pi, leaving no optional part out.
import { beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { cp, mkdir, mkdtemp } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";

import type { HarnessId, ModelId } from "harness-bridge";
import { runConformance, type ConformanceScenarios, type ConformanceSubject } from "harness-bridge/conformance";

import { stopService } from "../../src/pi/client";
import {
  askDialog,
  busyUntilAborted,
  callServerTool,
  childProcess,
  FAKE_PI_COMMANDS,
  FAKE_PI_EXTENSION_SCENARIOS,
  FAKE_PI_MODEL,
  failingTurn,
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
import { connectFakePi, pidsMatching } from "../support/piSessions";
import { closeIdleProcess, startQuietService, usePi } from "../support/quietService";

const execFileAsync = promisify(execFile);

const home = usePi();
let repository: string;

beforeAll(async () => {
  repository = join(home.root, "repository");
  await createRepository();
});

/** Stops the service and starts the next one, quiet as the first: a `connect` would start an ordinary one. */
async function replaceService(): Promise<void> {
  await stopService(home.stateDir);
  await startQuietService(home);
}

async function createRepository(): Promise<void> {
  await mkdir(repository);
  const git = (...args: string[]) => execFileAsync("git", args, { cwd: repository });
  await git("init", "--quiet", "--template=");
  await git("-c", "user.name=conformance", "-c", "user.email=conformance@invalid", "commit", "--quiet", "--allow-empty", "-m", "initial");
}

async function createWorkspace(): Promise<string> {
  const workspace = await mkdtemp(join(home.root, "workspace-"));
  await cp(repository, workspace, { recursive: true });
  return workspace;
}

// Every optional part is required: a suite silently skips what its subject leaves out.
const PI_SUBJECT: Required<ConformanceSubject> & { scenarios: Required<ConformanceScenarios> } = {
  name: "pi",
  connect: () => connectFakePi(home),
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
  closeIdleProcess: (session) => closeIdleProcess(home, session),
};

runConformance(PI_SUBJECT);

test("after the service stops, no process of the file is left", async () => {
  await stopService(home.stateDir);
  expect(await pidsMatching(home.root)).toEqual([]);
});
