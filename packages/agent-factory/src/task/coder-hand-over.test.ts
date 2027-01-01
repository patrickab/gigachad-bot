/** What the course of a coder's hand-over (`coder-hand-over.ts`) accepts, and when a coder that handed over counts as finished; both hosts act on it. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CODER_DONE, type Finding } from "agent-definitions/contracts";
import { takeHandOver } from "../agents/hand-over.ts";
import { checkCoderDone, type CoderDoneGiven, type CoderHandOver, createCoderHandOver } from "./coder-hand-over.ts";
import type { OpsDeps } from "./ops.ts";
import { rebuild, type Snapshot } from "./state.ts";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "coder-hand-over-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

function coderOfWave(wave: Awaited<ReturnType<OpsDeps["wave"]>>, snapshot: Partial<Snapshot> = {}, keepsChangelog = false) {
  const session = { dir, id: "session" };
  const handOver = createCoderHandOver({
    session: { snapshot: { round: 1, task: { title: "feat: add b" }, mergedCommit: null, commitMessage: null, ...snapshot } } as OpsDeps["session"],
    contextSession: () => session,
    appendEntry: () => undefined,
    taskRecord: async () => undefined,
    wave: async () => wave,
    logEntries: () => [],
    coderTool: () => CODER_DONE,
    keepsChangelog: async () => keepsChangelog,
  });
  return { session, handOver };
}

const waveOfPoint = { id: "w", mergeRefusal: null, testFiles: [], key: null, plan: null, pointIds: ["p1"], rejectedFindingIds: [] };

/** Whether the opened turn takes an answer to `finding`. */
async function isAcceptedAnswerTo(session: { dir: string; id: string }, finding: string): Promise<boolean> {
  const value = { done: "done", changes: [], open_points: [], findings: [{ finding, answer: "fixed", reason: "holds" }] };
  const { isAccepted } = await takeHandOver(session, CODER_DONE, value, (written, given) => checkCoderDone(written, { values: {}, given }));
  return isAccepted;
}

test("the opened turn accepts an answer to a point the task's wave names and refuses one to another", async () => {
  const { session, handOver } = coderOfWave(waveOfPoint);
  await handOver.open(false);
  expect([await isAcceptedAnswerTo(session, "p2"), await isAcceptedAnswerTo(session, "p1")]).toEqual([false, true]);
});

test("after a rejecting review of the task the opened turn gives its rejecting ids beside the points", async () => {
  const finding = (id: string, severity: Finding["severity"]): Finding => ({ id, file: "a.ts", line: 1, severity, claim: "x", failing_scenario: null, fix: null });
  const review = (status: string, findings: Finding[]) => ({ type: "custom", customType: "factory-review", data: { round: 1, status, approved: false, findings }, timestamp: "t" });
  const task = { type: "custom", customType: "factory-task", data: { title: "feat: add b" }, timestamp: "t" };
  // A failed review afterwards judged nothing.
  const snapshot = rebuild([task, review("ok", [finding("r1", "high"), finding("m1", "medium")]), review("malformed", [])]);
  const { session, handOver } = coderOfWave(waveOfPoint, snapshot);
  await handOver.open(false);
  const accepted = [];
  for (const id of ["m1", "r1", "p1"]) accepted.push(await isAcceptedAnswerTo(session, id));
  expect(accepted).toEqual([false, true, true]);
});

test.each<[string, string, string, boolean]>([
  ["by its name", "Fix finding-7.", "finding-7", true],
  ["in a list behind the word", "Findings 183, 235 and 237 for the views.", "finding-235", true],
  ["by number, answered as the bare number", "the last parts of findings 245 and 347", "347", true],
  ["by a review finding's id", "Fix what 3fa9c01b reports.", "3fa9c01b", true],
  ["nowhere", "Fix finding-7.", "finding-8", false],
  ["only as a date", "The findings of 2026-12-28 stay.", "2026", false],
  ["only as a count", "42 refusals, see finding-7.", "42", false],
  ["only within a longer id", "See commit 3fa9c01b7d.", "3fa9c01b", false],
])("an answer to a finding the request names %s: %#", async (_case, request, finding, isAccepted) => {
  const { session, handOver } = coderOfWave(null, { task: { title: "feat: add b", request } as Snapshot["task"] });
  await handOver.open(false);
  expect(await isAcceptedAnswerTo(session, finding)).toBe(isAccepted);
});

const refusedFields = (value: object, given: Partial<CoderDoneGiven>): string[] => {
  const unfinished = given.isStopped ? { unfinished: { files: [], next_steps: [] } } : {};
  try {
    checkCoderDone({ done: "done", open_points: [], ...unfinished, ...value }, { values: {}, given: { findings: [], isStopped: false, ...given } });
    return [];
  } catch (error) {
    return (error as Error).message.split("; ").map((fault) => fault.split(":")[0]!);
  }
};

const CHANGES = { changes: ["b is new"] };
const TITLED = { title: "feat: add b", needsChangelog: false };
const UNTITLED = { title: null, needsChangelog: false };
const LOGGED = { title: "feat: add b", needsChangelog: true };

test.each<[string, object, Partial<CoderDoneGiven>, string[]]>([
  ["changes of a titled task", CHANGES, { commit: TITLED }, []],
  ["no changes", {}, { commit: TITLED }, ["changes"]],
  ["no changes of a stopped round", {}, { commit: TITLED, isStopped: true }, []],
  ["changes of a stopped round without a needed title", CHANGES, { commit: UNTITLED, isStopped: true }, ["title"]],
  ["no changes where the thread's tool takes none", {}, {}, []],
  ["a faulty bullet", { changes: ["b is new", "- c is new"] }, { commit: TITLED }, ["changes[1]"]],
  ["a needed title left out", CHANGES, { commit: UNTITLED }, ["title"]],
  ["a faulty title without changes", { changes: [], title: "Add b" }, { commit: UNTITLED }, ["title"]],
  ["a needed title in plain words", { ...CHANGES, title: "Add b" }, { commit: UNTITLED }, ["title"]],
  ["a needed title", { ...CHANGES, title: "feat: add b" }, { commit: UNTITLED }, []],
  ["a needed changelog entry left out", CHANGES, { commit: LOGGED }, ["changelog"]],
  ["a blank changelog entry", { ...CHANGES, changelog: " " }, { commit: LOGGED }, ["changelog"]],
  ["a needed changelog entry", { ...CHANGES, changelog: "- b" }, { commit: LOGGED }, []],
  ["a task that changed nothing", { changes: [] }, { commit: { title: null, needsChangelog: true } }, []],
])("a hand-over with %s", (_name, value, given, expected) => {
  expect(refusedFields(value, given)).toEqual(expected);
});

const PLAIN = { task: { title: "Add b" } } as Partial<Snapshot>;
const HANDED_OVER = { commitMessage: { title: "feat: add b", body: "" } };

test.each<[string, Partial<Snapshot>, boolean, boolean, string[]]>([
  ["with a commit title", {}, true, true, []],
  ["outside a wave where a changelog is kept", {}, false, true, ["changelog"]],
  ["in plain words", PLAIN, true, false, ["title"]],
  ["in plain words whose earlier hand-over gave a title", { ...PLAIN, ...HANDED_OVER }, true, false, []],
  ["that merged before", { mergedCommit: "abc" }, true, false, ["title"]],
])("what a task %s needs beside its changes", async (_name, snapshot, isOfWave, keepsChangelog, missing) => {
  const { session, handOver } = coderOfWave(isOfWave ? waveOfPoint : null, snapshot, keepsChangelog);
  await handOver.open(false);
  let given: unknown;
  await takeHandOver(session, CODER_DONE, { done: "done", open_points: [] }, (_value, opened) => void (given = opened));
  expect(refusedFields(CHANGES, given as CoderDoneGiven)).toEqual(missing);
});

test.each<[string, (handOver: CoderHandOver) => void, boolean]>([
  ["right after the call", (handOver) => handOver.stepEnded([CODER_DONE.name]), true],
  ["after a message sent during the call's step", (handOver) => (handOver.steered(), handOver.stepEnded([CODER_DONE.name])), false],
  ["after a message sent later", (handOver) => (handOver.stepEnded([CODER_DONE.name]), handOver.steered()), false],
  ["once its run goes on with a message", (handOver) => (handOver.stepEnded([CODER_DONE.name]), handOver.goesOn()), false],
  ["after a step that read the message and called again", (handOver) => (handOver.steered(), handOver.stepEnded(["read"]), handOver.stepEnded([CODER_DONE.name])), true],
])("a coder counts as finished %s: %#", async (_case, happens, isFinished) => {
  const { session, handOver } = coderOfWave(null);
  await handOver.open(false);
  await takeHandOver(session, CODER_DONE, { done: "done", open_points: [] }, () => undefined);
  happens(handOver);
  expect(await handOver.isHandedOver()).toBe(isFinished);
});
