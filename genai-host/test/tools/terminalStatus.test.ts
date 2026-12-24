/**
 * The `terminal` tool's status line (contract thread-features-seams, "genai-host -> backend"): key `agent-proc`, text
 * `<n> running` per session, set only when the count changes, cleared (null) when the last process ends, and reported
 * again by a restarted genai-host, which also reports what ended while it was down. Hermetic: a tmux socket and state directory per test, the tmux server killed afterwards.
 * The watcher's own timer is slowed down so each test drives its passes through `poll()`.
 */
import { afterEach, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createProcessTools, type ProcessTools, type ProcessToolsOptions } from "../../src/tools/process";
import { fakeToolDeps, startToolServer, TEST_SESSION, type FakeToolDeps, type TestToolServer } from "../support/toolServer";

const MANUAL_POLL_INTERVAL_MS = 600_000;
const WAIT_TIMEOUT_MS = 10_000;
const WAIT_STEP_MS = 50;
/** Covers the two seconds a finished run's window still holds its name. */
const RESTARTED_NAME_TEST_TIMEOUT_MS = 15_000;
const STATUS_KEY = "agent-proc";

type Terminal = { deps: FakeToolDeps; processTools: ProcessTools; server: TestToolServer };

const cleanups: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

async function terminalOptions(): Promise<ProcessToolsOptions> {
  const root = await mkdtemp(join(tmpdir(), "terminal-status-test-"));
  const tmuxSocketPath = join(root, "tmux.sock");
  cleanups.push(async () => {
    spawnSync("tmux", ["-S", tmuxSocketPath, "kill-server"]);
    await rm(root, { recursive: true, force: true });
  });
  return { stateDirectory: join(root, "state"), tmuxSocketPath, pollIntervalMs: MANUAL_POLL_INTERVAL_MS, isolateFromService: false };
}

/** A terminal tool over `options`, as one genai-host process would run it. */
async function startTerminal(options: ProcessToolsOptions): Promise<Terminal> {
  const deps = fakeToolDeps({ sessionWorkspace: async () => tmpdir() });
  const processTools = createProcessTools(deps, options);
  cleanups.push(async () => processTools.close());
  const server = await startToolServer({ tools: processTools.tools });
  cleanups.push(() => server.close());
  return { deps, processTools, server };
}

async function run(terminal: Terminal, args: Parameters<TestToolServer["callTool"]>[1]): Promise<void> {
  const result = await terminal.server.callTool("terminal", args);
  if (result.isError) throw new Error(`terminal ${JSON.stringify(args)} failed: ${result.text}`);
  await terminal.processTools.poll();
}

function statusTexts(terminal: Terminal): (string | null)[] {
  for (const status of terminal.deps.statuses) expect({ session: status.session, key: status.key }).toEqual({ session: TEST_SESSION, key: STATUS_KEY });
  return terminal.deps.statuses.map((status) => status.text);
}

async function waitForStatusCount(terminal: Terminal, count: number): Promise<void> {
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while (terminal.deps.statuses.length < count) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${count} status lines, got ${JSON.stringify(statusTexts(terminal))}`);
    await terminal.processTools.poll();
    await Bun.sleep(WAIT_STEP_MS);
  }
}

async function waitForLastStatus(terminal: Terminal, text: string | null): Promise<void> {
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while (terminal.deps.statuses.at(-1)?.text !== text) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for status ${text}, got ${JSON.stringify(statusTexts(terminal))}`);
    await terminal.processTools.poll();
    await Bun.sleep(WAIT_STEP_MS);
  }
}

/** The run files in `options`' state directory whose name ends with `suffix`. */
async function runFiles(options: ProcessToolsOptions, suffix: string): Promise<string[]> {
  const paths = await readdir(options.stateDirectory, { recursive: true });
  return paths.filter((path) => path.endsWith(suffix)).map((path) => join(options.stateDirectory, path));
}

async function waitForRunFile(options: ProcessToolsOptions, suffix: string): Promise<void> {
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while ((await runFiles(options, suffix)).length === 0) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for a file ending with ${suffix}`);
    await Bun.sleep(WAIT_STEP_MS);
  }
}

test("reports the running count only when it changes and clears it when the last process ends", async () => {
  const terminal = await startTerminal(await terminalOptions());

  await run(terminal, { op: "start", name: "server", command: "sleep 30" });
  await terminal.processTools.poll();
  await run(terminal, { op: "start", name: "build", command: "sleep 30" });
  await run(terminal, { op: "stop", name: "server" });
  await waitForStatusCount(terminal, 3);
  await run(terminal, { op: "stop", name: "build" });
  await waitForStatusCount(terminal, 4);

  expect(statusTexts(terminal)).toEqual(["1 running", "2 running", "1 running", null]);
});

const RESTART_CASES: { case: string; command: string; expected: string | null }[] = [
  { case: "a process still running", command: "sleep 30", expected: "1 running" },
  { case: "no process running", command: "true", expected: null },
];

test.each(RESTART_CASES)("a restarted genai-host reports the line again with $case", async ({ command, expected }) => {
  const options = await terminalOptions();
  const earlier = await startTerminal(options);
  await run(earlier, { op: "start", name: "server", command });
  await waitForLastStatus(earlier, expected);

  const restarted = await startTerminal(options);
  await restarted.processTools.poll();

  expect(statusTexts(restarted)).toEqual([expected]);
});

test("after a restart a run that ended meanwhile is reported once and later passes read no finished run", async () => {
  const options = await terminalOptions();
  const earlier = await startTerminal(options);
  await run(earlier, { op: "start", name: "reported", command: "true" });
  await waitForLastStatus(earlier, null);
  const releaseFile = join(options.stateDirectory, "release");
  await run(earlier, { op: "start", name: "meanwhile", command: `until [ -e '${releaseFile}' ]; do sleep 0.05; done; exit 3` });
  earlier.processTools.close();
  await Bun.write(releaseFile, "");
  await waitForRunFile(options, "meanwhile.exit");

  const restarted = await startTerminal(options);
  await restarted.processTools.poll();
  // A pass that still read these runs would find their exits unreported and report them again
  for (const reportedMark of await runFiles(options, ".reported")) await rm(reportedMark);
  await restarted.processTools.poll();

  expect(restarted.deps.injections.map(({ context }) => context.summary)).toEqual(["agent-meanwhile exited 3"]);
  expect(statusTexts(restarted)).toEqual([null]);
  const listed = await restarted.server.callTool("terminal", { op: "list" });
  expect(listed.text.split("\n").map((row) => row.split("\t").slice(0, 2)).sort()).toEqual([
    ["agent-meanwhile", "exited 3"],
    ["agent-reported", "exited 0"],
  ]);
});

test("a finished name started again is watched again", async () => {
  const terminal = await startTerminal(await terminalOptions());
  await run(terminal, { op: "start", name: "job", command: "exit 3" });
  await waitForLastStatus(terminal, null);
  // The window outlives the exit code, and the name is taken until it is gone
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while ((await terminal.server.callTool("terminal", { op: "start", name: "job", command: "exit 4" })).isError) {
    if (Date.now() > deadline) throw new Error("timed out waiting for the name to be free");
    await Bun.sleep(WAIT_STEP_MS);
  }
  await waitForLastStatus(terminal, "1 running");
  await waitForLastStatus(terminal, null);

  expect(terminal.deps.injections.map(({ context }) => context.summary)).toEqual(["agent-job exited 3", "agent-job exited 4"]);
}, RESTARTED_NAME_TEST_TIMEOUT_MS);
