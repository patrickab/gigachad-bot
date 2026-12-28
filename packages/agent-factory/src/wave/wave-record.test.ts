/** The fold and the pure readers of wave events (`wave-record.ts`), read back through the store (`wave-test-kit.ts`). */
import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { awaitsStandstillTurn, awaitsWaveRuling, givenTaskCount, hasClosingMinorsTask, activeStages, orchestratedGoal, untoldContractChanges, untoldMessages, waveLanding, type WaveEvent } from "./wave-record.ts";
import type { WaveStage } from "../answers.ts";
import { appendWaveEvents, createWave, readWave } from "./wave-store.ts";
import { declaration, read, spec } from "./wave-test-kit.ts";
import { restoreEnv } from "../base/base-test-kit.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-waves-test-")));
const savedEnv = { ...process.env };
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");
process.env.MEMORY_STORE_ROOT = join(scratch, "stores");

afterAll(() => {
  restoreEnv(savedEnv);
  rmSync(scratch, { recursive: true, force: true });
});

beforeEach(() => {
  rmSync(join(scratch, "agent"), { recursive: true, force: true });
  rmSync(join(scratch, "stores"), { recursive: true, force: true });
});

/** Ids of the waves this file creates beside `read`'s (its counter starts at 100 in `wave-test-kit.ts`). */
let waves = 900;

describe("foldWave", () => {

  test("a goal update clears the orchestration until a turn on that goal ends; orchestratedGoal names the last turn's goal", async () => {
    const readGoalWave = async (events: WaveEvent[]) => {
      const id = `${String(waves++).padStart(8, "0")}-0000-4000-8000-000000000000`;
      await createWave(declaration(id, { goal: "G0" }));
      await appendWaveEvents(id, events);
      return readWave(id);
    };
    const orchestratedG0: WaveEvent = { at: "t1", kind: "orchestrated", summary: "s0", goal: "G0" };
    const toG1: WaveEvent = { at: "t2", kind: "update", goal: "G1" };
    const cases: [WaveEvent[], [string | undefined, string | null, string | null]][] = [
      [[], ["G0", null, null]],
      [[{ at: "t1", kind: "orchestrated", summary: "s0", goal: "G0" }], ["G0", "s0", "G0"]],
      [[orchestratedG0, toG1], ["G1", null, "G0"]],
      [[orchestratedG0, toG1, { at: "t3", kind: "orchestrated", summary: "s1", goal: "G1" }], ["G1", "s1", "G1"]],
      [[orchestratedG0, toG1, { at: "t3", kind: "update", goal: "G2" }, { at: "t4", kind: "orchestrated", summary: "s1", goal: "G1" }], ["G2", null, "G1"]],
    ];
    for (const [events, expected] of cases) {
      const file = await readGoalWave(events);
      expect([file.fold.goal, file.fold.orchestration, orchestratedGoal(file)]).toEqual(expected);
    }
    const updated = await readGoalWave([toG1, { at: "t3", kind: "update", title: "T" }]);
    expect(updated.fold.updates.map((update) => update.fields)).toEqual([["goal"], ["title"]]);
  });

  test("returning to orchestrating ends the review: tasks may merge again", async () => {
    const reviewed: WaveEvent[] = [{ at: "t1", kind: "stage", stage: "reviewing", reason: null }, { at: "t2", kind: "stage", stage: "blocked", reason: "rejected" }];
    expect((await read(reviewed)).reviewBegan).toBe(true);
    expect((await read([...reviewed, { at: "t3", kind: "stage", stage: "orchestrating", reason: null }])).reviewBegan).toBe(false);
  });

  test("isBuilt turns true at a built stage or at merged, stays through a return to building, and is false for an earlier release's log at reviewing", async () => {
    const stage = (name: WaveStage, built?: true): WaveEvent => ({ at: "t1", kind: "stage", stage: name, reason: null, ...(built === undefined ? {} : { built }) });
    const cases: [WaveEvent[], boolean][] = [
      [[stage("building"), stage("blocked")], false],
      [[stage("building", true)], true],
      [[stage("building", true), stage("reviewing"), stage("building")], true],
      [[stage("reviewing", true), stage("blocked"), stage("building")], true],
      [[stage("reviewing")], false],
      [[stage("reviewing"), stage("merging")], false],
      [[stage("reviewing"), stage("merging"), stage("merged")], true],
    ];
    for (const [events, isBuilt] of cases) expect((await read(events)).isBuilt).toBe(isBuilt);
  });

  test("mergeHold sums the closed holds and keeps the start of an open one", async () => {
    const at = (minute: number) => `2026-01-01T00:0${minute}:00.000Z`;
    const held = (minute: number): WaveEvent => ({ at: at(minute), kind: "stage", stage: "building", reason: null, built: true });
    const heldByDetail = (minute: number): WaveEvent => ({ at: at(minute), kind: "stage", stage: "building", reason: null, detail: "its tasks are done; it reviews once the waves it comes after merged: f6cb8809" });
    const added = (minute: number): WaveEvent => ({ at: at(minute), kind: "tasks", tasks: [spec("a")] });
    const reviewing = (minute: number): WaveEvent => ({ at: at(minute), kind: "stage", stage: "reviewing", reason: null });
    const MINUTE_MS = 60_000;
    const cases: [name: string, events: WaveEvent[], ms: number, since: string | null][] = [
      ["no hold", [reviewing(1)], 0, null],
      ["closed by a stage change", [held(1), reviewing(3)], 2 * MINUTE_MS, null],
      ["reopened after an added task", [held(1), added(2), held(5), reviewing(8)], 4 * MINUTE_MS, null],
      ["open", [held(1), added(2), held(5)], MINUTE_MS, at(5)],
      ["a repeated event of an open hold", [held(1), held(3), reviewing(4)], 3 * MINUTE_MS, null],
      ["told by the detail of an earlier release", [heldByDetail(1), reviewing(3)], 2 * MINUTE_MS, null],
    ];
    for (const [name, events, ms, since] of cases) expect([name, (await read(events)).mergeHold]).toEqual([name, { ms, since }]);
  });

  test("tasks and task: specs in order, ids once started; unknown keys and repeated keys change nothing", async () => {
    const fold = await read([
      { at: "t1", kind: "tasks", tasks: [spec("a"), spec("b", ["a"])] },
      { at: "t2", kind: "task", key: "a", taskId: "id-a", sessionId: "s-a" },
      { at: "t3", kind: "task", key: "zz", taskId: "id-z", sessionId: "s-z" },
      { at: "t4", kind: "tasks", tasks: [spec("c", ["a", "b"]), { ...spec("a"), title: "dup" }] },
    ]);
    expect(fold.tasks).toEqual([
      { ...spec("a"), started: true, sessionId: "s-a" },
      { ...spec("b", ["a"]), started: false, sessionId: null },
      { ...spec("c", ["a", "b"]), started: false, sessionId: null },
    ]);
  });

  test("tasks added by the plan count neither as given tasks nor as reviewer fixes; the fold tells the closing minors task", async () => {
    const given: WaveEvent = { at: "t1", kind: "tasks", tasks: [spec("a"), spec("b")] };
    const carried: WaveEvent = { at: "t2", kind: "tasks", tasks: [spec("minors-11111111")], by: "plan", points: ["p1", "p2"] };
    const closing: WaveEvent = { at: "t3", kind: "tasks", tasks: [spec("minors-22222222")], by: "plan", points: ["p3"], closing: true };

    const withCarried = await read([given, carried]);
    expect([givenTaskCount(withCarried), withCarried.fixes, hasClosingMinorsTask(withCarried)]).toEqual([2, 0, false]);
    const withClosing = await read([given, carried, closing]);
    expect([givenTaskCount(withClosing), withClosing.fixes, hasClosingMinorsTask(withClosing)]).toEqual([2, 0, true]);
    expect(withClosing.minorsTasks).toEqual([
      { key: "minors-11111111", points: ["p1", "p2"], closing: false },
      { key: "minors-22222222", points: ["p3"], closing: true },
    ]);
  });

  test("stage: the last one wins, the reason only while blocked", async () => {
    const blocked = await read([
      { at: "t1", kind: "stage", stage: "reviewing", reason: null },
      { at: "t2", kind: "stage", stage: "blocked", reason: "conflict" },
    ]);
    expect([blocked.stage, blocked.reason]).toEqual(["blocked", "conflict"]);
    const reviewing = await read([{ at: "t1", kind: "stage", stage: "reviewing", reason: "gates" }]);
    expect([reviewing.stage, reviewing.reason]).toEqual(["reviewing", null]);
  });

  test("gate, review and merge collect in order; merge keeps the last", async () => {
    const review = {
      round: 1,
      sessionId: "r-1",
      agent: { tier: "big" as const, model: "anthropic/claude", thinking: null },
      verdict: "rejected" as const,
      status: "ok",
      findings: [{ id: "f1", severity: "high" as const, file: "src/a.ts", line: 3, claim: "wrong", failing_scenario: null, fix: null }],
      usage: { input: 10, output: 5, cacheRead: 40, cacheWrite: 2, cost: 0.1 },
      wallMs: 900,
    };
    const step = (exitCode: number, durationMs: number, outputTail: string, flaky?: string[]) => ({ argv: ["bun", "test"], exitCode, killed: false, durationMs, outputTail, ...(flaky === undefined ? {} : { flaky }) });
    const fold = await read([
      { at: "t1", kind: "gate", phase: "review", steps: [step(0, 60, "types ok", ["a > b"]), step(0, 40, "tests ok")], commit: "c1" },
      { at: "t2", kind: "review", ...review },
      { at: "t3", kind: "gate", phase: "merge", steps: [step(1, 50, "1 failed")] },
      { at: "t4", kind: "merge", from: "abc", to: "def" },
      { at: "t5", kind: "merge", from: "def", to: "fed" },
    ]);
    expect(fold.gates).toEqual([
      { at: "t1", phase: "review", passed: true, wallMs: 100, log: "tests ok", flaky: ["a > b"] },
      { at: "t3", phase: "merge", passed: false, wallMs: 50, log: "1 failed" },
    ]);
    expect(fold.gatedCommit).toBe("c1");
    expect(fold.reviews).toEqual([{ at: "t2", ...review }]);
    expect(fold.merge).toEqual({ at: "t5", from: "def", to: "fed" });
  });

  test("reviews of the old form fold into findings with an id and the text as claim", async () => {
    const review = {
      round: 1,
      sessionId: "r-1",
      agent: { tier: "big" as const, model: "anthropic/claude", thinking: null },
      verdict: "rejected" as const,
      status: "ok",
      findings: [{ severity: "major", file: "src/a.ts", line: 3, text: "wrong" }],
      usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 },
      wallMs: 1,
    };
    const fold = await read([
      { at: "t1", kind: "task_review", key: "a", taskId: "id-a", tree: "t", base: "b", change: "c", contracts: null, ...review },
      { at: "t2", kind: "review", ...review },
    ]);
    const finding = { id: expect.any(String), severity: "high" as const, file: "src/a.ts", line: 3, claim: "wrong", failing_scenario: null, fix: null };
    expect([fold.taskReviews[0]!.findings, fold.reviews[0]!.findings]).toEqual([[finding], [finding]]);
  });

});

test("an update event sets the given body fields of a structured task and names them", async () => {
  const unitTest = { file: "src/a.test.ts", kind: "lasting" as const, proves: "a works" };
  const declared = { key: "a", title: "Task a", change: "do a", contracts: [{ name: "core" }], tests: [], after: [], id: "id-a" };
  const tests = [unitTest];
  const fold = await read([
    { at: "t1", kind: "tasks", tasks: [declared] },
    { at: "t2", kind: "update", key: "a", tests, contracts: [{ name: "api" }] },
  ]);
  expect(fold.tasks[0]).toMatchObject({ change: "do a", contracts: [{ name: "api" }], tests });
  expect(fold.updates.at(-1)?.fields.toSorted()).toEqual(["contracts", "tests"]);
});

test("the kept figures of an ended wave count findings under today's severities; a record from before tables has none", async () => {
  const reviewer = { findings: { blocker: 1, major: 2, minor: 3 }, reviews: { approved: 1, rejected: 1, failed: 0 }, tokensPerReview: null, changeFindings: { total: 3, ledToChange: 1 } };
  const facts = { runs: [], tasks: [], began: "t1", ended: "t2" };
  const recorded = (table: object | undefined) => ({ at: "t2", kind: "kept", ...facts, ...(table === undefined ? {} : { table }) }) as unknown as WaveEvent;

  const fold = await read([recorded({ rows: [{ role: "reviewer", reviewer }, { role: "coder" }] })]);
  const counts = { critical: 1, high: 2, medium: 3 };
  expect(fold.kept).toEqual({ ...facts, table: { rows: [{ role: "reviewer", reviewer: { ...reviewer, findings: counts } }, { role: "coder" }] } } as never);
  expect((await read([recorded(undefined)])).kept).toEqual(facts as never);
});

test("the active stages of a wave come from its stored stage, its tasks, its scouts and its orchestrator, several at once", () => {
  const cases: [Parameters<typeof activeStages>[0], string[]][] = [
    [{ stage: "queued", tasks: ["pending"], scouting: false, orchestrating: false }, ["queued"]],
    [{ stage: "orchestrating", tasks: [], scouting: true, orchestrating: true }, ["scouting", "orchestrating"]],
    [{ stage: "orchestrating", tasks: ["running", "pending"], scouting: false, orchestrating: true }, ["orchestrating", "building"]],
    [{ stage: "orchestrating", tasks: ["done"], scouting: false, orchestrating: false }, []],
    [{ stage: "building", tasks: ["waiting_answer"], scouting: true, orchestrating: false }, ["scouting", "building"]],
    [{ stage: "reviewing", tasks: ["done"], scouting: false, orchestrating: false }, ["reviewing"]],
    [{ stage: "merging", tasks: ["done"], scouting: false, orchestrating: false }, ["merging"]],
    [{ stage: "merged", tasks: ["done"], scouting: false, orchestrating: false }, []],
  ];
  for (const [facts, stages] of cases) expect(activeStages(facts)).toEqual(stages);
});

describe("messages and a changed order", () => {

  test("an update with the wave's after queues it again until its start", async () => {
    for (const goal of [undefined, "G"]) {
      const events: WaveEvent[] = [{ at: "t1", kind: "tasks", tasks: [spec("a")] }, { at: "t2", kind: "update", after: ["w9"] }];
      const queued = await read(events, { goal });
      expect([queued.stage, queued.started, queued.after]).toEqual(["queued", false, ["w9"]]);
      expect(queued.updates.map((update) => update.fields)).toEqual([["after"]]);
      const started = await read([...events, { at: "t3", kind: "start", base: "b1" }], { goal });
      expect([started.started, started.stage]).toEqual([true, goal === undefined ? "building" : "orchestrating"]);
    }
  });

  test("a changed after drops the conflicts with their tasks, also from what other tasks wait for", async () => {
    const changed = await read([
      { at: "t1", kind: "tasks", tasks: [spec("a")] },
      { at: "t2", kind: "conflict", phase: "sync", key: "conflict-1", head: "h", onto: "o", files: ["g.txt"], from: { kind: "source", id: "w8" } },
      { at: "t3", kind: "tasks", tasks: [spec("conflict-1"), { ...spec("b"), after: ["conflict-1", "a"] }] },
      { at: "t4", kind: "update", after: ["w9"] },
    ]);
    expect([changed.conflicts, changed.tasks.map((task) => [task.key, task.after])]).toEqual([[], [["a", []], ["b", ["a"]]]]);
  });

  test("untoldMessages: the messages after those told, each with the question it answers", () => {
    const question = (text: string, taskId: string | null = null): WaveEvent => ({ at: "t", kind: "note", by: "orchestrator", taskId, text });
    const message = (text: string): WaveEvent => ({ at: "t", kind: "message", text });
    const told = (count: number): WaveEvent => ({ at: "t", kind: "told", count });
    const cases: [WaveEvent[], { text: string; question: string | null }[]][] = [
      [[], []],
      [[question("Q1"), message("M1")], [{ text: "M1", question: "Q1" }]],
      [[question("Q1"), message("M1"), told(1)], []],
      [[question("Q1"), message("M1"), told(1), message("M2")], [{ text: "M2", question: null }]],
      [[message("M1"), message("M2"), told(1)], [{ text: "M2", question: null }]],
      [[question("coder's", "task-1"), message("M1")], [{ text: "M1", question: null }]],
    ];
    for (const [events, untold] of cases) expect(untoldMessages(events)).toEqual(untold.map((message) => ({ at: "t", ...message })));
  });

  test("untoldContractChanges: the changes after those told, never the wave's own writes", () => {
    const changes = [{ path: "run/contract/api/x", old: null, new: "x" }];
    const contract = (name: string, author: { by?: string; orchestrator?: string } = {}): WaveEvent => ({ at: "t", kind: "contract", name, paths: [], changes, done: [], ...author });
    const told = (count: number, contracts?: number): WaveEvent => ({ at: "t", kind: "told", count, ...(contracts === undefined ? {} : { contracts }) });
    const cases: [WaveEvent[], string[]][] = [
      [[], []],
      [[contract("other", { orchestrator: "w2" }), contract("session", { by: "s1" }), contract("nobody")], ["other", "session", "nobody"]],
      [[contract("own", { orchestrator: "w1" })], []],
      [[contract("first"), told(0, 1), contract("later")], ["later"]],
      [[contract("first"), told(1)], ["first"]],
    ];
    for (const [events, untold] of cases) expect(untoldContractChanges(events, "w1").map((event) => (event.kind === "contract" ? event.name : ""))).toEqual(untold);
  });

  test("awaitsStandstillTurn: until a turn was told of this standstill or ruled on one of its tasks since", () => {
    const standstill = { since: "t2", tasks: ["a"] };
    const told = (since?: string): WaveEvent => ({ at: "t3", kind: "told", count: 0, ...(since === undefined ? {} : { standstill: since }) });
    const ruling = (key: string | null, at: string): WaveEvent => ({ at, kind: "ruling", key });
    const cases: [events: WaveEvent[], isOrchestrated: boolean, expected: boolean][] = [
      [[], true, true],
      [[], false, false],
      [[told("t2")], true, false],
      [[told("t1"), told()], true, true],
      [[ruling("a", "t2")], true, false],
      [[ruling("a", "t1"), ruling("b", "t3"), ruling(null, "t3")], true, true],
    ];
    for (const [events, isOrchestrated, expected] of cases) expect(awaitsStandstillTurn(events, isOrchestrated, standstill)).toBe(expected);
  });

  test("awaitsWaveRuling: an orchestrated wave blocked as rejected awaits one ruling since its block", () => {
    const rejected: WaveEvent = { at: "t2", kind: "stage", stage: "blocked", reason: "rejected" };
    const reviewing: WaveEvent = { at: "t1", kind: "stage", stage: "reviewing", reason: null };
    const ruled: WaveEvent = { at: "t3", kind: "ruling", key: null };
    const cases: [events: WaveEvent[], isOrchestrated: boolean, expected: boolean][] = [
      [[reviewing, rejected], true, true],
      [[reviewing, rejected, ruled], true, false],
      [[reviewing, rejected], false, false],
      [[reviewing, { ...rejected, reason: "infra" }], true, false],
    ];
    for (const [events, isOrchestrated, expected] of cases) expect(awaitsWaveRuling("blocked", isOrchestrated, events)).toBe(expected);
  });
});

test("a wave's changelog entry is its orchestrator's; an empty one falls back to its tasks' titles", async () => {
  const landing = async (text: string) => {
    const { id } = await read([{ at: "t1", kind: "tasks", tasks: [spec("a")] }, { at: "t2", kind: "changelog", text }]);
    return waveLanding(await readWave(id));
  };
  expect((await landing("- you can press it")).text).toBe("- you can press it");
  expect((await landing("")).text).toContain(spec("a").title);
});
