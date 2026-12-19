// The t3 adapter against the fork's real headless server: the conformance suites through the public entries,
// connectT3's own failures, the harnesses' capabilities and that nothing is left running. Turns run offline on the
// fake Pi CLI, which the rig sets as `pi-bare`'s binary; the fake Claude CLI is only `claudeAgent`'s binary, so that
// non-bare harness is listed as installed. One server for the file, stopped by its last test.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { EngineError, type HarnessId, type ModelId } from "harness-bridge";
import { runConformance } from "harness-bridge/conformance";
import { connectT3 } from "harness-bridge/t3";

import { writeFakeClaudeLauncher } from "../support/fakeClaude";
import {
  busyUntilAborted,
  FAKE_PI_MODEL,
  failingTurn,
  fakePiPrompt,
  loadedDefinition,
  reasoning,
  reply,
  revealPrompt,
  revealSteer,
  streamedText,
  toolCall,
  writeFakePiLauncher,
  writeFileToolCall,
} from "../support/fakePi";
import { isProcessAlive, startT3Server, type T3Server } from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const UNREACHABLE_URL = "http://127.0.0.1:1";

const execFileAsync = promisify(execFile);

let root: string;
let fakePiDirectory: string;
let fakeClaudeDirectory: string;
let server: T3Server;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-conformance-"));
  fakePiDirectory = join(root, "fake-pi");
  await mkdir(fakePiDirectory);
  fakeClaudeDirectory = join(root, "fake-claude");
  await mkdir(fakeClaudeDirectory);
  server = await startT3Server({
    providerConfig: {
      "pi-bare": { binaryPath: await writeFakePiLauncher(fakePiDirectory) },
      claudeAgent: { binaryPath: await writeFakeClaudeLauncher(fakeClaudeDirectory) },
    },
  });
}, SERVER_START_TIMEOUT_MS);

afterAll(async () => {
  await server?.stop();
  if (root) await rm(root, { recursive: true, force: true });
});

/** A fresh git repository with one initial commit, removed with the file's temp root. */
async function createWorkspace(): Promise<string> {
  const workspace = await mkdtemp(join(root, "workspace-"));
  const git = (...args: string[]) => execFileAsync("git", args, { cwd: workspace });
  await git("init", "--quiet");
  await git("-c", "user.name=conformance", "-c", "user.email=conformance@invalid", "commit", "--quiet", "--allow-empty", "-m", "initial");
  return workspace;
}

runConformance({
  name: "t3",
  connect: () => connectT3(server),
  harness: "pi-bare" as HarnessId,
  model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
  workspace: createWorkspace,
  scenarios: {
    slowReply: () => streamedText(["one\n\n", "two\n\n", "three"], { pauseMs: 450 }),
    reasoning: () => fakePiPrompt(reasoning("thinking it over"), streamedText(["done"], { pauseMs: 0 })),
    toolCall: ({ fails = false } = {}) =>
      toolCall({ name: "lookup", input: { query: "x" }, output: fails ? "not found" : "found", isError: fails }),
    writeFile: writeFileToolCall,
    fail: () => failingTurn("scripted failure"),
    busy: busyUntilAborted,
    reply,
    loadedDefinition,
    revealPrompt,
    revealSteer,
  },
  toolNames: { read: "read", write: "write", edit: "edit", bash: "bash", grep: "grep", find: "find", ls: "ls" },
  extras: { extensions: [] },
});

async function engineErrorOf(operation: Promise<unknown>): Promise<EngineError> {
  const error = await operation.then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(EngineError);
  return error as EngineError;
}

test("a non-bare harness declares no capability and pi-bare declares the engine's", async () => {
  const engine = await connectT3(server);
  try {
    const harnesses = await engine.harnesses();
    const capabilitiesOf = (id: string) => harnesses.find((harness) => harness.id === id)?.capabilities;
    expect(capabilitiesOf("claudeAgent")).toEqual(new Set());
    expect(capabilitiesOf("pi-bare")).toEqual(engine.capabilities);
  } finally {
    await engine.close();
  }
});

test("connectT3 rejects a bad token as unauthorized", async () => {
  const error = await engineErrorOf(connectT3({ url: server.url, token: "wrong-token" }));
  expect(error.code).toBe("unauthorized");
});

test("connectT3 rejects an unreachable server as unavailable", async () => {
  const error = await engineErrorOf(connectT3({ url: UNREACHABLE_URL, token: server.token }));
  expect(error.code).toBe("unavailable");
});

test("after the server stops, no server or fake Pi process is left", async () => {
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakePiDirectory)).toEqual([]);
  expect(await processesRunningFrom(fakeClaudeDirectory)).toEqual([]);
});

const PGREP_NO_MATCH_EXIT_CODE = 1;

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
