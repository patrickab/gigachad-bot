/** What the course of a coder's hand-over (`coder-hand-over.ts`) accepts, and when a coder that handed over counts as finished; both hosts act on it. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CODER_DONE } from "agent-definitions/contracts";
import { takeHandOver } from "../agents/hand-over.ts";
import { checkCoderDone, type CoderHandOver, createCoderHandOver } from "./coder-hand-over.ts";
import type { OpsDeps } from "./ops.ts";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "coder-hand-over-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

function coderOfWave(wave: Awaited<ReturnType<OpsDeps["wave"]>>) {
  const session = { dir, id: "session" };
  const handOver = createCoderHandOver({
    session: { snapshot: { round: 1 } } as OpsDeps["session"],
    contextSession: () => session,
    appendEntry: () => undefined,
    taskRecord: async () => undefined,
    wave: async () => wave,
    logEntries: () => [],
    hasTool: () => true,
  });
  return { session, handOver };
}

test("the opened turn accepts an answer to a point the task's wave names and refuses one to another", async () => {
  const { session, handOver } = coderOfWave({ id: "w", mergeRefusal: null, testFiles: [], key: null, plan: null, pointIds: ["p1"] });
  await handOver.open({ isStopped: false, isAskedForCommit: false });
  const isAcceptedAnswerTo = async (finding: string) => {
    const value = { done: "done", open_points: [], findings: [{ finding, answer: "fixed", reason: "holds" }] };
    const { isAccepted } = await takeHandOver(session, CODER_DONE, value, (written, given) => checkCoderDone(written, { values: {}, given }));
    return isAccepted;
  };
  expect([await isAcceptedAnswerTo("p2"), await isAcceptedAnswerTo("p1")]).toEqual([false, true]);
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
