// The t3 adapter's conformance on harness `codex-bare`, against the fork's real headless server with the fake Codex
// executable as the instance's binary, and that nothing is left running afterwards. One server for the file,
// stopped by its last test. Codex takes no tool list and no extras: `toolNames` is empty and `extras` left out.
// `usageMeters` are the meters the fork derives from the fake's rate limits (a ChatGPT login on OpenAI's route).
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { HarnessId, ModelId } from "harness-bridge";
import { runConformance } from "harness-bridge/conformance";
import { connectT3 } from "harness-bridge/t3";

import {
  busy,
  callServerTool,
  fail,
  FAKE_CODEX_MODEL,
  FAKE_CODEX_USAGE_METERS,
  listServerTools,
  loadedDefinition,
  reasoning,
  reply,
  reportUsage,
  slowReply,
  toolCall,
  writeFakeCodexLauncher,
  writeFile,
} from "../support/fakeCodex";
import { endIdleHarnessProcess, isProcessAlive, startT3Server, type T3Server } from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const HARNESS = "codex-bare" as HarnessId;
const PGREP_NO_MATCH_EXIT_CODE = 1;

const execFileAsync = promisify(execFile);

let root: string;
let fakeCodexDirectory: string;
let server: T3Server;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-conformance-codex-"));
  fakeCodexDirectory = join(root, "fake-codex");
  await mkdir(fakeCodexDirectory);
  const binaryPath = await writeFakeCodexLauncher(fakeCodexDirectory);
  server = await startT3Server({ providerConfig: { [HARNESS]: { binaryPath } } });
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
  name: "t3 codex-bare",
  connect: () => connectT3(server),
  harness: HARNESS,
  model: FAKE_CODEX_MODEL.model as ModelId,
  workspace: createWorkspace,
  scenarios: {
    slowReply,
    reasoning,
    toolCall,
    writeFile,
    fail,
    busy,
    reportUsage,
    reply,
    loadedDefinition,
    listServerTools,
    callServerTool,
  },
  toolNames: {},
  reportsTurnUsage: true,
  usageMeters: FAKE_CODEX_USAGE_METERS,
  closeIdleProcess: (session) => endIdleHarnessProcess(server, session),
});

test("after the server stops, no server or fake Codex process is left", async () => {
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakeCodexDirectory)).toEqual([]);
});

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
