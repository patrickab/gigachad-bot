/** Test support for the `terminal` tool: a tool server over it with fake dependencies, its own tmux socket and state folder, and runs recorded on disk without a process. */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { SessionId } from "harness-bridge";
import { createProcessTools, type ProcessTools, type ProcessToolsOptions } from "../../src/tools/process";
import { fakeToolDeps, startToolServer, TEST_ROLE, TEST_SESSION, type FakeToolDeps, type TestToolServer, type ToolDepsOverrides } from "../support/toolServer";

export const POLL_INTERVAL_MS = 100;
const WAIT_TIMEOUT_MS = 10_000;
const WAIT_STEP_MS = 50;
/** Dates a recorded run ahead: it counts as starting, never as lost, however slow the test. */
const NEVER_LOST_MS = 3_600_000;

export type ServedTerminal = {
  deps: FakeToolDeps;
  processTools: ProcessTools;
  server: TestToolServer;
};

export type TerminalHarness = ServedTerminal & {
  stateDirectory: string;
  tmuxSocketPath: string;
  workspace: string;
};

/** A run on disk, of the test session unless `session` says otherwise; without `exit` it still runs. */
export type RecordedRun = { name: string; session?: SessionId; exit?: string; output?: string; isReported?: boolean };

const cleanups: (() => Promise<void>)[] = [];

/** Ends what `onCleanUp` registered; every test file using this one runs it after each test. */
export async function cleanUpTerminals(): Promise<void> {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
}

export function onCleanUp(cleanup: () => Promise<void>): void {
  cleanups.push(cleanup);
}

function recordedRunPath(stateDirectory: string, name: string, session: SessionId): string {
  const sessionFolder = `gc-${createHash("sha256").update(session).digest("hex").slice(0, 12)}`;
  return join(stateDirectory, sessionFolder, name);
}

/** Leaves `run` on disk as an earlier genai-host would; only tools created afterwards watch it. */
export async function recordRun(stateDirectory: string, run: RecordedRun): Promise<void> {
  const session = run.session ?? TEST_SESSION;
  const path = recordedRunPath(stateDirectory, run.name, session);
  const startedAt = Date.now() + NEVER_LOST_MS;
  const record = { session, role: TEST_ROLE, name: run.name, command: "true", cwd: tmpdir(), notify: null, startedAt };
  await mkdir(dirname(path), { recursive: true });
  await writeFile(`${path}.json`, JSON.stringify(record));
  await writeFile(`${path}.log`, run.output ?? "");
  if (run.isReported) await writeFile(`${path}.reported`, "");
  if (run.exit !== undefined) await endRecordedRun(stateDirectory, run.name, run.exit, session);
}

/** Records the exit in one step, so a pass meanwhile never reads a half-written one. */
export async function endRecordedRun(stateDirectory: string, name: string, exit: string, session: SessionId = TEST_SESSION): Promise<void> {
  const path = recordedRunPath(stateDirectory, name, session);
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

/** A tool server over a `terminal` tool on `options`, as one genai-host process would run it. */
export async function serveTerminal(options: ProcessToolsOptions, overrides: ToolDepsOverrides): Promise<ServedTerminal> {
  const deps = fakeToolDeps(overrides);
  const processTools = createProcessTools(deps, options);
  onCleanUp(async () => processTools.close());
  const server = await startToolServer({ tools: processTools.tools });
  onCleanUp(() => server.close());
  return { deps, processTools, server };
}

export async function startTerminal(
  overrides: ToolDepsOverrides = {},
  recordedRuns: RecordedRun[] = [],
  processOptions: Pick<ProcessToolsOptions, "hangupGraceMs" | "minRefusalSpanMs"> = {},
): Promise<TerminalHarness> {
  const { options, workspace } = await temporaryTerminalOptions();
  const { stateDirectory, tmuxSocketPath } = options;
  for (const run of recordedRuns) await recordRun(stateDirectory, run);
  const terminal = await serveTerminal({ ...options, ...processOptions }, { sessionWorkspace: async () => workspace, ...overrides });
  return { ...terminal, stateDirectory, tmuxSocketPath, workspace };
}

/** Closes the harness's `terminal` tool and creates the next one on the same state folder and tmux socket. */
export function restartTerminal(harness: TerminalHarness): ProcessTools {
  harness.processTools.close();
  const { stateDirectory, tmuxSocketPath } = harness;
  const restarted = createProcessTools(harness.deps, { stateDirectory, tmuxSocketPath, pollIntervalMs: POLL_INTERVAL_MS, isolateFromService: false });
  onCleanUp(async () => restarted.close());
  return restarted;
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
