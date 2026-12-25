/**
 * How the `terminal` tool reports a background process that ended (contract engine-choice, "A background process that
 * ended"): a UI-only `processExit` part for people, then injected context asking the agent to react; the wake line
 * only where the engine cannot take injected context. What is reported is tested with runs recorded on disk; a lost
 * process and one started during a report are real ones in tmux. Real exits, masking, `notify` and `stop`: terminal.test.ts.
 */
import { afterEach, describe, expect, setSystemTime, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type InjectedContext, type SessionId } from "harness-bridge";
import type { PublishedUiPart } from "../../src/tools/deps";
import { createProcessTools } from "../../src/tools/process";
import { fakeToolDeps, TEST_ROLE, TEST_SESSION } from "../support/toolServer";
import { callTerminal, cleanUpTerminals, endRecordedRun, logContaining, onCleanUp, POLL_INTERVAL_MS, recordRun, startTerminal, waitFor, type RecordedRun, type TerminalHarness } from "./terminalHarness";

/** Longer than a run without window and exit code counts as starting, before it is lost. */
const BEYOND_STARTING_MS = 6_000;
const OUTPUT_LINE = "unique output line";

afterEach(async () => {
  setSystemTime();
  await cleanUpTerminals();
});

type ExitReport = { kind: "part"; part: PublishedUiPart } | { kind: "injection"; session: SessionId; context: InjectedContext; at: string };

/** A terminal whose exit reports are recorded in the order they happen. */
async function recordingTerminal(recordedRuns: RecordedRun[] = []): Promise<{ harness: TerminalHarness; reports: ExitReport[] }> {
  const reports: ExitReport[] = [];
  const harness = await startTerminal({
    publishUiPart: async (part) => {
      reports.push({ kind: "part", part });
    },
    injectContext: async (session, context) => {
      reports.push({ kind: "injection", session, context, at: new Date().toISOString() });
    },
  }, recordedRuns);
  return { harness, reports };
}

/** One `processExit` part with the output, then one injection without it that asks for a reaction; no wake. */
function expectOneExitReport(harness: TerminalHarness, reports: ExitReport[], expected: { exit: string; outcome: InjectedContext["outcome"] }): void {
  expect(reports.map((report) => report.kind)).toEqual(["part", "injection"]);
  const [published, injected] = reports as [Extract<ExitReport, { kind: "part" }>, Extract<ExitReport, { kind: "injection" }>];

  expect(published.part).toMatchObject({ session: TEST_SESSION, role: TEST_ROLE, tool: "terminal" });
  expect(published.part.content).toMatchObject({ type: "processExit", process: "agent-job", exit: expected.exit });
  expect((published.part.content as { output: string }).output).toContain(OUTPUT_LINE);
  expect(published.part.at <= injected.at).toBe(true);

  expect(injected.session).toBe(TEST_SESSION);
  expect(injected.context).toMatchObject({ react: true, source: { kind: "process", name: "agent-job" }, outcome: expected.outcome });
  expect(injected.context.summary).toContain("agent-job");
  expect(injected.context.summary).not.toContain("\n");
  expect(injected.context.text).not.toContain(OUTPUT_LINE);
  expect(harness.deps.wakes).toEqual([]);
}

describe("a process that ends by itself", () => {
  test.each([
    { way: "exit 0", exit: "0", outcome: "success" },
    { way: "a non-zero code", exit: "3", outcome: "error" },
  ] as const)("$way: one processExit part, then one injection asking for a reaction", async ({ exit, outcome }) => {
    const { harness, reports } = await recordingTerminal([{ name: "job", exit, output: `${OUTPUT_LINE}\n` }]);
    await harness.processTools.poll();
    await harness.processTools.poll();
    expectOneExitReport(harness, reports, { exit, outcome });
  });

  test("lost: one processExit part, then one injection asking for a reaction", async () => {
    const { harness, reports } = await recordingTerminal();
    await callTerminal(harness, { op: "start", name: "job", command: `echo ${OUTPUT_LINE}; sleep 100` });
    await logContaining(harness, "job", OUTPUT_LINE);
    spawnSync("tmux", ["-S", harness.tmuxSocketPath, "kill-server"]);
    setSystemTime(new Date(Date.now() + BEYOND_STARTING_MS));

    await waitFor("the injection", () => reports.find((report) => report.kind === "injection"));
    await harness.processTools.poll();
    expectOneExitReport(harness, reports, { exit: "lost", outcome: "error" });
  });

  for (const code of ["unsupported", "not_found", "conflict"] as const) {
    test(`an injection rejected as ${code} falls back to the wake line`, async () => {
      const injectContext = async () => {
        throw new EngineError(code, "this session takes no injected context");
      };
      const harness = await startTerminal({ injectContext }, [{ name: "job", exit: "3" }]);
      await harness.processTools.poll();

      const wake = harness.deps.wakes[0];
      expect(wake?.session).toBe(TEST_SESSION);
      expect(wake?.line).toContain("agent-job exited 3");
      expect(harness.deps.publishedUiParts).toHaveLength(1);
    });
  }
});

/** `recordRun` for another session than the test session. */
async function recordExitedRun(stateDirectory: string, session: SessionId, name: string): Promise<void> {
  const folder = join(stateDirectory, `gc-${createHash("sha256").update(session).digest("hex").slice(0, 12)}`);
  const record = { session, role: TEST_ROLE, name, command: "true", cwd: tmpdir(), notify: null, startedAt: Date.now() };
  await mkdir(folder, { recursive: true });
  await writeFile(join(folder, `${name}.json`), JSON.stringify(record));
  await writeFile(join(folder, `${name}.log`), "");
  await writeFile(join(folder, `${name}.exit`), "0\n");
}

test("a slow exit report delays the same session's next one, but no other session's", async () => {
  const stateDirectory = await mkdtemp(join(tmpdir(), "terminal-"));
  onCleanUp(() => rm(stateDirectory, { recursive: true, force: true }));
  const otherSession = "other-session" as SessionId;
  await recordRun(stateDirectory, { name: "first", exit: "0" });
  await recordRun(stateDirectory, { name: "second", exit: "0" });
  await recordExitedRun(stateDirectory, otherSession, "job");

  const slowReport = Promise.withResolvers<void>();
  const injected: SessionId[] = [];
  const injectContext = async (session: SessionId) => {
    injected.push(session);
    if (session === TEST_SESSION) await slowReport.promise;
  };
  const tmuxSocketPath = join(stateDirectory, "tmux.sock");
  const options = { stateDirectory, tmuxSocketPath, pollIntervalMs: POLL_INTERVAL_MS, isolateFromService: false };
  const processTools = createProcessTools(fakeToolDeps({ injectContext }), options);
  onCleanUp(async () => processTools.close());

  await waitFor("both sessions' first report", () => injected.length === 2 || undefined);
  expect(new Set(injected)).toEqual(new Set([TEST_SESSION, otherSession]));

  slowReport.resolve();
  await processTools.poll();
  expect(injected.filter((session) => session === TEST_SESSION)).toHaveLength(2);
});

describe("a process started while another one's exit is being reported", () => {
  const cases = [
    { name: "a new name", hasEarlierRun: false },
    { name: "the name of a run whose window is gone", hasEarlierRun: true },
  ];
  test.each(cases)("under $name: is not taken for lost and its own exit is reported", async ({ hasEarlierRun }) => {
    const reportStarted = Promise.withResolvers<void>();
    const reportReleased = Promise.withResolvers<void>();
    const notifyError = async () => {
      reportStarted.resolve();
      await reportReleased.promise;
    };
    const harness = await startTerminal({ notifyError }, [{ name: "failing" }]);
    const summaries = () => harness.deps.injections.map(({ context }) => context.summary);

    if (hasEarlierRun) {
      await callTerminal(harness, { op: "start", name: "later", command: "sleep 100" });
      spawnSync("tmux", ["-S", harness.tmuxSocketPath, "kill-window", "-t", ":agent-later"]);
      // The pass running now may still have seen the window
      await harness.processTools.poll();
    }
    await endRecordedRun(harness.stateDirectory, "failing", "3");
    await reportStarted.promise;
    const started = await callTerminal(harness, { op: "start", name: "later", command: "until [ -e end ]; do sleep 0.05; done; exit 4" });
    expect(started.text).toContain("started agent-later");
    setSystemTime(new Date(Date.now() + BEYOND_STARTING_MS));
    reportReleased.resolve();
    await harness.processTools.poll();
    setSystemTime();
    expect(summaries()).toEqual(["agent-failing exited 3"]);

    await Bun.write(join(harness.workspace, "end"), "");
    await waitFor("the later run's report", () => summaries().length > 1);
    expect(summaries()).toEqual(["agent-failing exited 3", "agent-later exited 4"]);
  });
});
