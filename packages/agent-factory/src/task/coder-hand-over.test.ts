/** What the course of a coder's hand-over (`coder-hand-over.ts`) accepts, and when a coder that handed over counts as finished; both hosts act on it. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CODER_DONE, type Finding } from "agent-definitions/contracts";
import { takeHandOver } from "../agents/hand-over.ts";
import { checkCoderDone, type CoderHandOver, createCoderHandOver } from "./coder-hand-over.ts";
import type { OpsDeps } from "./ops.ts";
import { rebuild, type Snapshot } from "./state.ts";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "coder-hand-over-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

function coderOfWave(wave: Awaited<ReturnType<OpsDeps["wave"]>>, snapshot: Partial<Snapshot> = {}) {
  const session = { dir, id: "session" };
  const handOver = createCoderHandOver({
    session: { snapshot: { round: 1, ...snapshot } } as OpsDeps["session"],
    contextSession: () => session,
    appendEntry: () => undefined,
    taskRecord: async () => undefined,
    wave: async () => wave,
    logEntries: () => [],
    hasTool: () => true,
  });
  return { session, handOver };
}

const waveOfPoint = { id: "w", mergeRefusal: null, testFiles: [], key: null, plan: null, pointIds: ["p1"], rejectedFindingIds: [] };

/** Whether the opened turn takes an answer to `finding`. */
async function isAcceptedAnswerTo(session: { dir: string; id: string }, finding: string): Promise<boolean> {
  const value = { done: "done", open_points: [], findings: [{ finding, answer: "fixed", reason: "holds" }] };
  const { isAccepted } = await takeHandOver(session, CODER_DONE, value, (written, given) => checkCoderDone(written, { values: {}, given }));
  return isAccepted;
}

test("the opened turn accepts an answer to a point the task's wave names and refuses one to another", async () => {
  const { session, handOver } = coderOfWave(waveOfPoint);
  await handOver.open({ isStopped: false, isAskedForCommit: false });
  expect([await isAcceptedAnswerTo(session, "p2"), await isAcceptedAnswerTo(session, "p1")]).toEqual([false, true]);
});

test("after a rejecting review of the task the opened turn gives its rejecting ids beside the points", async () => {
  const finding = (id: string, severity: Finding["severity"]): Finding => ({ id, file: "a.ts", line: 1, severity, claim: "x", failing_scenario: null, fix: null });
  const review = (status: string, findings: Finding[]) => ({ type: "custom", customType: "factory-review", data: { round: 1, status, approved: false, findings }, timestamp: "t" });
  const task = { type: "custom", customType: "factory-task", data: {}, timestamp: "t" };
  // A failed review afterwards judged nothing.
  const snapshot = rebuild([task, review("ok", [finding("r1", "high"), finding("m1", "medium")]), review("malformed", [])]);
  const { session, handOver } = coderOfWave(waveOfPoint, snapshot);
  await handOver.open({ isStopped: false, isAskedForCommit: false });
  const accepted = [];
  for (const id of ["m1", "r1", "p1"]) accepted.push(await isAcceptedAnswerTo(session, id));
  expect(accepted).toEqual([false, true, true]);
});

test.each<[string, (handOver: CoderHandOver) => void, boolean]>([
  ["right after the call", (handOver) => handOver.stepEnded([CODER_DONE.name]), true],
  ["after a message sent during the call's step", (handOver) => (handOver.steered(), handOver.stepEnded([CODER_DONE.name])), false],
  ["after a message sent later", (handOver) => (handOver.stepEnded([CODER_DONE.name]), handOver.steered()), false],
  ["once its run goes on with a message", (handOver) => (handOver.stepEnded([CODER_DONE.name]), handOver.goesOn()), false],
  ["after a step that read the message and called again", (handOver) => (handOver.steered(), handOver.stepEnded(["read"]), handOver.stepEnded([CODER_DONE.name])), true],
])("a coder counts as finished %s: %#", async (_case, happens, isFinished) => {
  const { session, handOver } = coderOfWave(null);
  await handOver.open({ isStopped: false, isAskedForCommit: false });
  await takeHandOver(session, CODER_DONE, { done: "done", open_points: [] }, () => undefined);
  happens(handOver);
  expect(await handOver.isHandedOver()).toBe(isFinished);
});
