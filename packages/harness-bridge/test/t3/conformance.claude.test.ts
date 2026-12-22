// The conformance suites on the t3 adapter's `claude-bare` harness, against the fork's real headless server.
// Turns run offline on the fake Claude CLI, which the rig sets as `claude-bare`'s binary. One server for the file,
// stopped by its last test, which also proves no server or fake Claude process outlives it.
// - `toolNames` are Claude Code's own tool names, stated here independently of the adapter's table, so the suites
//   prove the adapter's mapping; `ls` has no Claude tool, and Claude takes no `extras`
// - `usageMeters` are the meters the fork derives from the fake's `get_usage` rate limits
// - `toolHookLimits` are the Claude limits of the run-hooks contract: the fork's approval carries no tool input (a
//   write is seen as its transcript item: the fork's item kind and path), and Claude's read-only built-ins never ask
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
  FAKE_CLAUDE_MODEL,
  FAKE_CLAUDE_USAGE_METERS,
  holdSteer,
  listServerTools,
  loadedDefinition,
  readFile,
  reasoning,
  reply,
  reportUsage,
  slowReply,
  spawnSubagent,
  toolCall,
  writeFakeClaudeLauncher,
  writeFile,
} from "../support/fakeClaude";
import {
  endIdleHarnessProcess,
  isProcessAlive,
  openServerPreviewTab,
  startT3Server,
  type T3Server,
} from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const HARNESS = "claude-bare" as HarnessId;
const PGREP_NO_MATCH_EXIT_CODE = 1;

const execFileAsync = promisify(execFile);

let root: string;
let fakeClaudeDirectory: string;
let server: T3Server;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "harness-bridge-conformance-claude-"));
  fakeClaudeDirectory = join(root, "fake-claude");
  await mkdir(fakeClaudeDirectory);
  const binaryPath = await writeFakeClaudeLauncher(fakeClaudeDirectory);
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
  name: "t3 claude-bare",
  connect: () => connectT3(server),
  harness: HARNESS,
  model: FAKE_CLAUDE_MODEL as ModelId,
  workspace: createWorkspace,
  scenarios: {
    slowReply,
    reasoning,
    toolCall,
    writeFile,
    readFile,
    fail,
    busy,
    reportUsage,
    reply,
    loadedDefinition,
    listServerTools,
    callServerTool,
    spawnSubagent,
    holdSteer,
  },
  toolNames: {
    read: "Read",
    write: "Write",
    edit: "Edit",
    bash: "Bash",
    grep: "Grep",
    find: "Glob",
    web_fetch: "WebFetch",
    web_search: "WebSearch",
  },
  reportsTurnUsage: true,
  toolHookLimits: { isFileCallSeenAsItem: true, isReadToolUngateable: true },
  usageMeters: FAKE_CLAUDE_USAGE_METERS,
  // The rig blocks the browser download, so the agent's own tool cannot open one: test/t3/browser.test.ts proves it.
  openBrowser: (session) => openServerPreviewTab(server, session),
  closeIdleProcess: (session) => endIdleHarnessProcess(server, session),
});

// The run hooks suite skips its beforeTool tests where `toolHooks` is not declared: this keeps them from passing silently.
test("harnesses() lists toolHooks for claude-bare", async () => {
  const engine = await connectT3(server);
  try {
    const claude = (await engine.harnesses()).find((harness) => harness.id === HARNESS);
    expect(claude?.capabilities.has("toolHooks")).toBe(true);
  } finally {
    await engine.close();
  }
});

test("after the server stops, no server or fake Claude process is left", async () => {
  await server.stop();
  expect(isProcessAlive(-server.pid)).toBe(false);
  expect(await processesRunningFrom(fakeClaudeDirectory)).toEqual([]);
});

/** PIDs whose command line names `directory`. */
async function processesRunningFrom(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line.length > 0);
}
