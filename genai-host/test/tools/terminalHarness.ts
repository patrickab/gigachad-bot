/**
 * Test support for the `terminal` tool (src/tools/process.ts): a tool server over it with fake `ToolDeps`, its own tmux
 * socket and state directory, reached through MCP. Used by the terminal test files.
 * - Every test file using it runs `afterEach(cleanUpTerminals)`: it kills the tmux server and removes the directories,
 *   so no process outlives a test
 * - A test of what the watcher does with a run, not of a real process, gives the run as recorded on disk (`recordRun`):
 *   the files an earlier genai-host left, without tmux, a runner or waiting. They mirror process.ts's "State per run"
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { createProcessTools, type ProcessTools, type ProcessToolsOptions } from "../../src/tools/process";
import { fakeToolDeps, startToolServer, TEST_ROLE, TEST_SESSION, type FakeToolDeps, type TestToolServer, type ToolDepsOverrides } from "../support/toolServer";

export const POLL_INTERVAL_MS = 100;
const WAIT_TIMEOUT_MS = 10_000;
const WAIT_STEP_MS = 50;
/** Dates a recorded run without an exit so far ahead that it counts as starting, never as lost, however slow the test. */
const NEVER_LOST_MS = 3_600_000;

export type TerminalHarness = {
  deps: FakeToolDeps;
  processTools: ProcessTools;
  server: TestToolServer;
  stateDirectory: string;
  tmuxSocketPath: string;
  workspace: string;
};

/** A run of the test session on disk; without `exit` it still runs. */
export type RecordedRun = { name: string; exit?: string; output?: string; isReported?: boolean };

const cleanups: (() => Promise<void>)[] = [];

export async function cleanUpTerminals(): Promise<void> {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
}

/** Registers `cleanup` to run at the next `cleanUpTerminals`. */
export function onCleanUp(cleanup: () => Promise<void>): void {
  cleanups.push(cleanup);
}

function recordedRunPath(stateDirectory: string, name: string): string {
  const sessionFolder = `gc-${createHash("sha256").update(TEST_SESSION).digest("hex").slice(0, 12)}`;
  return join(stateDirectory, sessionFolder, name);
}

/** Leaves `run` on disk as an earlier genai-host would; only tools created afterwards watch it. */
export async function recordRun(stateDirectory: string, run: RecordedRun): Promise<void> {
  const path = recordedRunPath(stateDirectory, run.name);
  const startedAt = Date.now() + NEVER_LOST_MS;
  const record = { session: TEST_SESSION, role: TEST_ROLE, name: run.name, command: "true", cwd: tmpdir(), notify: null, startedAt };
  await mkdir(dirname(path), { recursive: true });
  await writeFile(`${path}.json`, JSON.stringify(record));
  await writeFile(`${path}.log`, run.output ?? "");
  if (run.isReported) await writeFile(`${path}.reported`, "");
  if (run.exit !== undefined) await endRecordedRun(stateDirectory, run.name, run.exit);
}

/** Records the exit in one step, so a pass meanwhile never reads a half-written one. */
export async function endRecordedRun(stateDirectory: string, name: string, exit: string): Promise<void> {
  const path = recordedRunPath(stateDirectory, name);
  await writeFile(`${path}.exit-draft`, `${exit}\n`);
  await rename(`${path}.exit-draft`, `${path}.exit`);
}

/** Options of a `terminal` tool in a folder of its own; `cleanUpTerminals` ends its tmux server and removes the folder. */
export async function temporaryTerminalOptions(): Promise<{ options: ProcessToolsOptions; workspace: string }> {
  const root = await mkdtemp(join(tmpdir(), "terminal-test-"));
  const workspace = join(root, "workspace");
  await mkdir(workspace);
  const tmuxSocketPath = join(root, "tmux.sock");
  onCleanUp(async () => {
    spawnSync("tmux", ["-S", tmuxSocketPath, "kill-server"]);
    await rm(root, { recursive: true, force: true });
  });
  const options = { stateDirectory: join(root, "state"), tmuxSocketPath, pollIntervalMs: POLL_INTERVAL_MS, isolateFromService: false };
  return { options, workspace };
}

export async function startTerminal(
  overrides: ToolDepsOverrides = {},
  recordedRuns: RecordedRun[] = [],
  processOptions: Pick<ProcessToolsOptions, "hangupGraceMs"> = {},
): Promise<TerminalHarness> {
  const { options, workspace } = await temporaryTerminalOptions();
  const { stateDirectory, tmuxSocketPath } = options;
  for (const run of recordedRuns) await recordRun(stateDirectory, run);
  const deps = fakeToolDeps({ sessionWorkspace: async () => workspace, ...overrides });
  const processTools = createProcessTools(deps, { ...options, ...processOptions });
  onCleanUp(async () => processTools.close());
  const server = await startToolServer({ tools: processTools.tools });
  onCleanUp(() => server.close());
  return { deps, processTools, server, stateDirectory, tmuxSocketPath, workspace };
}

export async function waitFor<T>(what: string, probe: () => T | undefined | Promise<T | undefined>): Promise<T> {
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const value = await probe();
    if (value !== undefined && value !== false) return value;
    await Bun.sleep(WAIT_STEP_MS);
  }
  throw new Error(`timed out waiting for ${what}`);
}

export async function callTerminal(harness: TerminalHarness, args: Parameters<TestToolServer["callTool"]>[1]) {
  return harness.server.callTool("terminal", args);
}

export async function logContaining(harness: TerminalHarness, name: string, text: string): Promise<string> {
  return waitFor(`"${text}" in the log of ${name}`, async () => {
    const result = await callTerminal(harness, { op: "logs", name });
    return result.text.includes(text) ? result.text : undefined;
  });
}
