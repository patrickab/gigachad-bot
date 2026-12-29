/** The status line the `terminal` tool reports for a session's running processes, with each test driving the poll passes. */
import { afterEach, expect, test } from "bun:test";
import { readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ProcessToolsOptions } from "../../src/tools/process";
import { TEST_SESSION, type TestToolServer } from "../support/toolServer";
import { cleanUpTerminals, recordRun, serveTerminal, temporaryTerminalOptions, waitFor, type ServedTerminal } from "./terminalHarness";

/** So long that each test drives the passes itself. */
const MANUAL_POLL_INTERVAL_MS = 600_000;
const STATUS_KEY = "agent-proc";

afterEach(cleanUpTerminals);

async function manualPollOptions(): Promise<ProcessToolsOptions> {
  const { options } = await temporaryTerminalOptions();
  return { ...options, pollIntervalMs: MANUAL_POLL_INTERVAL_MS };
}

function startTerminal(options: ProcessToolsOptions): Promise<ServedTerminal> {
  return serveTerminal(options, { sessionWorkspace: async () => tmpdir() });
}

async function run(terminal: ServedTerminal, args: Parameters<TestToolServer["callTool"]>[1]): Promise<void> {
  const result = await terminal.server.callTool("terminal", args);
  if (result.isError) throw new Error(`terminal ${JSON.stringify(args)} failed: ${result.text}`);
  await terminal.processTools.poll();
}

function statusTexts(terminal: ServedTerminal): (string | null)[] {
  for (const status of terminal.deps.statuses) expect({ session: status.session, key: status.key }).toEqual({ session: TEST_SESSION, key: STATUS_KEY });
  return terminal.deps.statuses.map((status) => status.text);
}

/** Drives passes until `isReached`. */
async function pollUntil(terminal: ServedTerminal, what: string, isReached: () => boolean): Promise<void> {
  await waitFor(what, async () => {
    if (isReached()) return true;
    await terminal.processTools.poll();
  });
}

async function waitForStatusCount(terminal: ServedTerminal, count: number): Promise<void> {
  await pollUntil(terminal, `${count} status lines`, () => terminal.deps.statuses.length >= count);
}

async function waitForLastStatus(terminal: ServedTerminal, text: string | null): Promise<void> {
  await pollUntil(terminal, `status ${text}`, () => terminal.deps.statuses.at(-1)?.text === text);
}

/** The run files in `options`' state directory whose name ends with `suffix`. */
async function runFiles(options: ProcessToolsOptions, suffix: string): Promise<string[]> {
  const paths = await readdir(options.stateDirectory, { recursive: true });
  return paths.filter((path) => path.endsWith(suffix)).map((path) => join(options.stateDirectory, path));
}

async function waitForRunFile(options: ProcessToolsOptions, suffix: string): Promise<void> {
  await waitFor(`a file ending with ${suffix}`, async () => (await runFiles(options, suffix)).length > 0);
}

test("reports the running count only when it changes and clears it when the last process ends", async () => {
  const options = await manualPollOptions();
  await recordRun(options.stateDirectory, { name: "server" });
  const terminal = await startTerminal(options);

  await terminal.processTools.poll();
  await terminal.processTools.poll();
  await run(terminal, { op: "start", name: "build", command: "sleep 30" });
  await run(terminal, { op: "stop", name: "server" });
  await waitForStatusCount(terminal, 3);
  await run(terminal, { op: "stop", name: "build" });
  await waitForStatusCount(terminal, 4);

  expect(statusTexts(terminal)).toEqual(["1 running", "2 running", "1 running", null]);
});

test("a restarted genai-host reports the line again with a process still running", async () => {
  const options = await manualPollOptions();
  const earlier = await startTerminal(options);
  await run(earlier, { op: "start", name: "server", command: "sleep 30" });
  await waitForLastStatus(earlier, "1 running");

  const restarted = await startTerminal(options);
  await restarted.processTools.poll();

  expect(statusTexts(restarted)).toEqual(["1 running"]);
});

test("a restarted genai-host reports the line again with no process running", async () => {
  const options = await manualPollOptions();
  await recordRun(options.stateDirectory, { name: "server", exit: "0", isReported: true });

  const restarted = await startTerminal(options);
  await restarted.processTools.poll();

  expect(statusTexts(restarted)).toEqual([null]);
});

test("after a restart a run that ended meanwhile is reported once and later passes read no finished run", async () => {
  const options = await manualPollOptions();
  await recordRun(options.stateDirectory, { name: "reported", exit: "0", isReported: true });
  const earlier = await startTerminal(options);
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
  const options = await manualPollOptions();
  await recordRun(options.stateDirectory, { name: "job", exit: "3" });
  const terminal = await startTerminal(options);
  await waitForLastStatus(terminal, null);
  await run(terminal, { op: "start", name: "job", command: "exit 4" });
  await waitForLastStatus(terminal, "1 running");
  await waitForLastStatus(terminal, null);

  expect(terminal.deps.injections.map(({ context }) => context.summary)).toEqual(["agent-job exited 3", "agent-job exited 4"]);
});
