/** The figures of `quality-baseline.ts` from agent records, wave logs and run facts in a temporary factory home; the engine that holds the transcripts is faked. */
import { expect, test } from "bun:test";
import { join } from "node:path";
import { EngineError, type Engine, type Json, type SessionId, type TranscriptItem, type TurnId, type TurnResult } from "harness-bridge";
import type { AgentRole } from "../src/agents/agent-roles.ts";
import { recordAgentLaunch, recordSessionThread } from "../src/agents/agent-runs.ts";
import { recordRunFact } from "../src/base/run-facts.ts";
import { caseDir, useCoreFixture } from "../src/task/core-test-kit.ts";
import { EMPTY_TABLE, review } from "../src/views/view-fixtures.ts";
import { appendWaveEvent, createWave } from "../src/wave/wave-store.ts";
import { qualityBaseline } from "./quality-baseline.ts";

useCoreFixture();

const WINDOW = { from: "2026-01-02T00:00:00.000Z", to: "2026-01-03T00:00:00.000Z" };
/** A time of the window's day, `minute` minutes after its noon. */
const at = (minute: number) => new Date(Date.parse("2026-01-02T12:00:00.000Z") + minute * 60_000).toISOString();
const BEFORE_WINDOW = "2026-01-01T12:00:00.000Z";
const NO_MISTAKES = { missing: 0, malformed: 0, refused: 0, failed: 0 };

const ANSWERED: TurnResult = { status: "completed", output: {} as Json, usage: null };
const failedBy = (reason: "error" | "output_invalid" | "output_missing"): TurnResult => ({ status: "failed", reason, message: reason });
const refusal = (time: string, result = ANSWERED): PlayedTurn => ({ time, prompt: "Your final answer was refused: no such id\nFix it.", result });

type PlayedTurn = { time: string; prompt?: string; result: TurnResult };

const transcripts = new Map<SessionId, PlayedTurn[]>();
const turnId = (thread: SessionId, index: number) => `${thread}#${index}` as TurnId;

/** The reads the script makes of an engine. */
const engine = {
  getSession: async (id: SessionId) => {
    if (!transcripts.has(id)) throw new EngineError("not_found", `no thread ${id}`);
    return { id, status: "idle" };
  },
  transcript: async (id: SessionId) => {
    const items = transcripts.get(id)!.map(({ time, prompt = "do it" }, index): TranscriptItem => ({ id: `${id}-${index}`, turn: turnId(id, index), at: time, type: "user", content: [{ type: "text", text: prompt }] }));
    return { items, nextCursor: null };
  },
  awaitTurn: async (turn: TurnId) => {
    const [thread, index] = turn.split("#") as [SessionId, string];
    return transcripts.get(thread)![Number(index)]!.result;
  },
} as Partial<Engine> as Engine;

/** Stores an agent whose thread the engine played `turns` in, or lost when null; answers its session id. */
async function storeAgent(role: AgentRole, turns: PlayedTurn[] | null, launchedAt = turns?.[0]?.time ?? at(0)): Promise<string> {
  const session = { dir: join(caseDir, "sessions"), id: crypto.randomUUID() };
  const thread = crypto.randomUUID() as SessionId;
  await recordAgentLaunch({ handle: `${role}:${session.id}`, role, caller: { kind: "wave", id: session.id }, session, at: launchedAt });
  await recordSessionThread(session, thread);
  if (turns !== null) transcripts.set(thread, turns);
  return session.id;
}

async function storeWave(): Promise<string> {
  const id = crypto.randomUUID();
  await createWave({ id, repo: caseDir, tag: "quality/w1", plan: null, title: "wave", request: "r", branch: "main-w1", target: "main", base: "abc", origin: null, createdAt: BEFORE_WINDOW, overrides: {} });
  return id;
}

const storeTaskReview = (wave: string, key: string, over: Partial<ReturnType<typeof review>>) =>
  appendWaveEvent(wave, { kind: "task_review", ...review("approved"), key, taskId: `task-${key}`, tree: "t", base: "b", change: "c", contracts: null, ...over });

test("counts an answer asked for again, a refused one and a malformed review for the role that gave them", async () => {
  await storeAgent("scout", [{ time: at(1), result: ANSWERED }]);
  await storeAgent("orchestrator", [{ time: at(1), result: ANSWERED }, refusal(at(2)), { time: at(3), result: ANSWERED }]);
  const askedAgain = await storeAgent("reviewer", [{ time: at(1), result: failedBy("output_invalid") }]);
  const askedForMissing = await storeAgent("reviewer", [{ time: at(1), result: failedBy("output_missing") }]);
  const malformed = await storeAgent("reviewer", [{ time: at(1), result: ANSWERED }, refusal(at(2)), refusal(at(3))]);
  const wave = await storeWave();
  await storeTaskReview(wave, "a", { sessionId: askedAgain, at: at(5) });
  await storeTaskReview(wave, "b", { sessionId: askedForMissing, at: at(5) });
  await storeTaskReview(wave, "c", { sessionId: malformed, at: at(5), verdict: "failed", status: "malformed" });

  const { handOvers, malformedReviews } = await qualityBaseline(WINDOW, engine);

  expect(handOvers.scout?.text).toEqual({ ...NO_MISTAKES, expected: 1, accepted: 1 });
  expect(handOvers.orchestrator?.text).toEqual({ ...NO_MISTAKES, expected: 2, accepted: 2, refused: 1 });
  expect(handOvers.reviewer?.text).toEqual({ expected: 3, accepted: 2, missing: 1, malformed: 1, refused: 3, failed: 1 });
  expect(malformedReviews).toEqual({ total: 1, earlierProcesses: 0 });
});

test("counts a turn with a recorded fact once, as the fact says", async () => {
  const session = await storeAgent("planner", [{ time: at(1), result: ANSWERED }, { time: at(10), result: ANSWERED }]);
  await recordRunFact({ fact: "hand_over", at: at(2), agent: "planner:p", role: "planner", wave: null, plan: null, session, path: "tool", expect: "required", outcome: "accepted", wasMissing: true, malformed: 0, refused: 0 });

  const { handOvers } = await qualityBaseline(WINDOW, engine);

  expect(handOvers.planner).toEqual({
    tool: { ...NO_MISTAKES, expected: 1, accepted: 1, missing: 1 },
    text: { ...NO_MISTAKES, expected: 1, accepted: 1 },
    recorded: 1,
    undecidable: 0,
  });
});

test("leaves out work outside the window and turns that broke off for another reason", async () => {
  await storeAgent("scout", [{ time: BEFORE_WINDOW, result: ANSWERED }, { time: at(1), result: failedBy("error") }, { time: at(2), result: ANSWERED }, { time: WINDOW.to, result: ANSWERED }]);
  const wave = await storeWave();
  await storeTaskReview(wave, "early", { at: BEFORE_WINDOW, verdict: "rejected" });
  await storeTaskReview(wave, "early", { at: at(1) });
  await storeTaskReview(wave, "rejected", { at: at(1), verdict: "failed", status: "failed" });
  await storeTaskReview(wave, "rejected", { at: at(2), verdict: "rejected" });
  await storeTaskReview(wave, "approved", { at: at(1) });

  const { handOvers, handOverSpan, firstReviews } = await qualityBaseline(WINDOW, engine);

  expect(handOvers.scout?.text?.expected).toBe(1);
  expect(handOverSpan).toEqual({ first: at(2), last: at(2) });
  expect(firstReviews).toEqual({ tasks: { rejected: 1, cases: 2 }, waves: { rejected: 0, cases: 0 } });
});

test("a count the stored data cannot tell is null", async () => {
  await storeAgent("scout", [{ time: at(1), result: ANSWERED }]);
  await storeAgent("scout", [{ time: at(1), result: failedBy("output_invalid") }]);
  await storeAgent("architect", [{ time: at(1), result: ANSWERED }, refusal(at(2)), refusal(at(3))]);
  await storeAgent("coder", [{ time: at(1), result: { status: "completed", usage: null } }]);
  await storeAgent("explainer", null);

  const { handOvers } = await qualityBaseline(WINDOW, engine);

  const allUnknown = { expected: null, accepted: null, missing: null, malformed: null, refused: null, failed: null };
  expect(handOvers.scout).toMatchObject({ text: { expected: 2, accepted: null, missing: 0, malformed: 1, refused: 0, failed: null }, undecidable: 1 });
  expect(handOvers.architect?.text).toEqual({ expected: 1, accepted: null, missing: 0, malformed: 0, refused: null, failed: null });
  expect(handOvers.coder?.text).toEqual(allUnknown);
  expect(handOvers.explainer?.text).toEqual(allUnknown);
});

test("cost per task leaves out a task one of whose agents has an unknown cost", async () => {
  const wave = await storeWave();
  const run = (id: string, task: string, dollars: number | null) => ({
    id, type: "coder" as const, origin: null, plan: null, wave, task, started: at(1), time: 1000, firstTurn: null, active: false,
    usage: dollars === null ? null : { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: dollars },
  });
  const tasks = ["cheap", "dear", "unknown"].map((key) => ({ key, id: `task-${key}`, role: "coder" as const, state: "done" as const, time: 1000 }));
  const runs = [run("coder:1", "task-cheap", 1), run("coder:2", "task-dear", 3), run("coder:3", "task-unknown", 5), run("scout:1", "task-unknown", null)];
  await appendWaveEvent(wave, { kind: "kept", runs, tasks, began: at(0), ended: at(30), table: { ...EMPTY_TABLE, wave } });

  const { costPerTask, roundsPerTask } = await qualityBaseline(WINDOW, engine);

  expect(costPerTask).toEqual({ mean: 2, median: 2, cases: 2 });
  expect(roundsPerTask).toBeNull();
});
