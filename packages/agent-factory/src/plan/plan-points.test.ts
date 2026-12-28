/** A plan's list of points (`plan-points.ts`): a wave's points, the list in the memory-store under the case's root, `points.close`. */
import { beforeEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { openBrainstorm } from "./brainstorm.ts";
import { callAction } from "../core.ts";
import { commitSettings, expectError } from "../base/base-test-kit.ts";
import { approvedPlanStore, fakeRecord, handOverEntry, makeRepo, startPlanStore, stateEntry, TASK_ENTRY, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { writeTask } from "../task/tasks.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { closingMinorsTask, pointId, planPoints, recordWavePoints, wavePoints, type Point } from "./plan-points.ts";
import type { MinorFinding, WaveStage, WaveView } from "../answers.ts";
import { wave, waveTask } from "../views/view-fixtures.ts";
import type { WaveEvent, WaveTaskEntry } from "../wave/wave-record.ts";
import { appendWaveEvent, createWave, readWave } from "../wave/wave-store.ts";

useCoreFixture();

const AT = "2025-01-01T00:00:00.000Z";
const findings: MinorFinding[] = [
  { round: 1, file: "src/a.ts", line: 3, text: "first", task: "a" },
  { round: 1, file: "src/a.ts", line: null, text: "second", task: "a" },
  { round: 1, file: "src/m.ts", line: 1, text: "third", task: "minors" },
  { round: 1, file: "", line: null, text: "fourth" },
];
const firstId = pointId(wave().id, { task: "a", kind: "minor", file: "src/a.ts", line: 3, text: "first" });
const leftNote = { kind: "left" as const, text: "not valid", task: "minors", point: firstId };
const withMinors = () => [waveTask("a", "done"), waveTask("minors", "done")];

const states = (points: Point[]) => points.map((point) => [point.text, point.state, point.why, point.task]);

describe("wavePoints", () => {
  test("every medium finding is an open point, also beside a done minors task with a left note", () => {
    const view = wave({ tasks: withMinors(), minors: findings, notes: [leftNote] });
    const allOpen = [["first", "open", null, "a"], ["second", "open", null, "a"], ["third", "open", null, "minors"], ["fourth", "open", null, null]];
    expect(states(wavePoints(view, []))).toEqual(allOpen);
  });

  test("notes and handovers to ended tasks are open points without a place", () => {
    const tasks = withMinors();
    const view = wave({ tasks, notes: [{ kind: "risk", text: "r", task: "a" }, { kind: "contract_change", text: "c", task: "a" }] });
    const events: WaveEvent[] = [
      { at: AT, kind: "note", text: "h", taskId: tasks[0].taskId, to: "b" },
      { at: AT, kind: "note", text: "plain", taskId: tasks[0].taskId },
    ];
    const points = wavePoints(view, events);
    expect(points.map((point) => [point.kind, point.task, point.state, point.file, point.line])).toEqual([
      ["risk", "a", "open", null, null],
      ["contract_change", "a", "open", null, null],
      ["handover", "a", "open", null, null],
    ]);
  });

  test("the same finding of two rounds is one point", () => {
    const view = wave({ minors: [findings[0], { ...findings[0], round: 2 }] });
    expect(wavePoints(view, [])).toHaveLength(1);
  });
});

describe("the plan's list", () => {
  let view: WaveView;
  let store: string;
  let repo: string;
  let planId: string;
  let id: string;

  /** Declares a wave of the store, building unless `stage` says otherwise; answers its id. */
  async function storeWave(tag: string, createdAt: string, stage?: WaveStage): Promise<string> {
    const waveId = crypto.randomUUID();
    await createWave({ id: waveId, repo, tag, plan: store, title: "feat: w", request: "r", branch: `main-${tag.replace("/", "-")}`, target: "main", base: "abc", origin: null, createdAt, overrides: {} });
    if (stage !== undefined) await appendWaveEvent(waveId, { kind: "stage", stage, reason: null });
    return waveId;
  }
  const minorsTasks = async (waveId: string) => (await readWave(waveId)).fold.minorsTasks;
  const minorsSpec = (key: string): WaveTaskEntry => ({ key, title: "fix: m", request: "m", after: [], id: crypto.randomUUID() });

  beforeEach(async () => {
    repo = makeRepo();
    const approved = await approvedPlanStore(repo);
    store = approved.plan.plan;
    planId = approved.planId;
    id = wave().id;
    await createWave({ id, repo, tag: "p/w1", plan: store, title: "feat: w", request: "r", branch: "main-p-w1", target: "main", base: "abc", origin: null, createdAt: AT, overrides: {} });
    view = wave({ id, repo, plan: store, tasks: [waveTask("a", "done")], minors: findings.slice(0, 2), notes: [{ kind: "risk", text: "r", task: "a" }] });
  });

  test("recording a wave twice keeps each point once, as brainstorm records of the plan", async () => {
    expect(await recordWavePoints(view, [])).toEqual({ fixed: 0, left: 0, open: 3, planOpen: 3 });
    expect((await recordWavePoints(view, [])).planOpen).toBe(3);
    const records = await (await openBrainstorm(repo)).logs.point.state();
    expect(records.map((record) => record.from)).toEqual([[planId], [planId], [planId]]);
    expect(await planPoints(store)).toHaveLength(3);
    expect(existsSync(join(memoryStoreRoot(), store, "run", "points.jsonl"))).toBe(false);
  });

  test("points.close closes, drops for good and refuses unknown ids; plans.report lists the same ids", async () => {
    await recordWavePoints(view, []);
    const [first, second, third] = await planPoints(store);
    const closed = (await callAction("points.close", { plan: store, ids: [third.id] })) as { open: number };
    expect(closed.open).toBe(2);
    expect((await planPoints(store)).find((point) => point.id === third.id)?.state).toBe("closed");

    await callAction("points.close", { plan: store, ids: [first.id], drop: true });
    await recordWavePoints(view, []);
    expect((await planPoints(store)).map((point) => point.id)).toEqual([second.id, third.id]);

    const before = await planPoints(store);
    await expectError(callAction("points.close", { plan: store, ids: [second.id, "ffffffff"] }), "not_found");
    expect(await planPoints(store)).toEqual(before);
    const report = (await callAction("plans.report", { plan: store })) as { points: { open: Point[]; closed: number } };
    expect([report.points.open.map((point) => point.id), report.points.closed]).toEqual([[second.id], 1]);
  });

  test("a merged wave carries its open minor points once, as one task of the store's first wave that has not begun its review", async () => {
    await storeWave("p/reviewing", "2025-01-01T00:00:01.000Z", "reviewing");
    const next = await storeWave("p/next", "2025-01-01T00:00:02.000Z");
    const later = await storeWave("p/later", "2025-01-01T00:00:03.000Z", "queued");
    await recordWavePoints(view, []);
    // The wave that took them moved on: the next one must not get them again.
    await appendWaveEvent(next, { kind: "stage", stage: "reviewing", reason: null });
    await recordWavePoints(view, []);

    const minorIds = wavePoints(view, []).filter((point) => point.kind === "minor").map((point) => point.id);
    expect(await minorsTasks(next)).toEqual([{ key: `minors-${id.slice(0, 8)}`, points: minorIds, closing: false }]);
    expect(await minorsTasks(later)).toEqual([]);
    const [task] = (await readWave(next)).fold.tasks;
    expect([task.title.startsWith("fix:"), task.model, minorIds.every((pointId) => JSON.stringify(task).includes(`[${pointId}]`))]).toEqual([true, "small", true]);
  });

  const noCarryCases: [string, () => Promise<string>][] = [
    ["no wave of the store before its review", () => storeWave("p/merged", "2025-01-01T00:00:01.000Z", "merged")],
    [
      "fixMinors off",
      async () => {
        commitSettings(repo, { fixMinors: false });
        return storeWave("p/next", "2025-01-01T00:00:01.000Z");
      },
    ],
  ];
  for (const [name, otherWave] of noCarryCases) {
    test(`no carried task with ${name}: the points stay open`, async () => {
      const other = await otherWave();
      expect((await recordWavePoints(view, [])).planOpen).toBe(3);
      expect(await minorsTasks(other)).toEqual([]);
    });
  }

  /** A done minors task `key` whose coder's session holds `entries`. */
  async function doneMinorsTask(key: string, entries: object[]) {
    const record = fakeRecord(crypto.randomUUID(), repo);
    await writeTask(record);
    writeSession(record, [{ type: "session", version: 3, id: record.sessionId, cwd: repo }, TASK_ENTRY, ...entries]);
    return { ...waveTask(key, "done"), taskId: record.id };
  }
  const settledPoints = async () => (await planPoints(store)).map((point) => [point.id, point.state, point.why]);

  test("only a point answered fixed closes: a rejected, left open or noted one stays open with its reason, an unmentioned one without", async () => {
    const five = [...findings, { round: 1, file: "src/e.ts", line: 5, text: "fifth", task: "a" }];
    await recordWavePoints(wave({ id, repo, plan: store, tasks: [waveTask("a", "done")], minors: five }), []);
    const [fixed, rejected, leftOpen, noted, unmentioned] = await planPoints(store);
    const key = `minors-${id.slice(0, 8)}`;
    const firstAnswers = [
      { finding: fixed.id, answer: "fixed" as const, reason: "done" },
      { finding: rejected.id, answer: "left_open" as const, reason: "too large" },
      { finding: leftOpen.id, answer: "left_open" as const, reason: "needs the owner" },
    ];
    // The second hand-over answers one finding again and repeats no other.
    const handOvers = [handOverEntry({ findings: firstAnswers }), handOverEntry({ findings: [{ finding: rejected.id, answer: "rejected", reason: "not valid" }] })];
    const merged = wave({ id, repo, plan: store, tasks: [await doneMinorsTask(key, handOvers)], notes: [{ kind: "left", text: "out of scope", task: key, point: noted.id }] });
    const given = [fixed, rejected, leftOpen, noted, unmentioned].map((point) => point.id);

    expect(await recordWavePoints(merged, [{ at: AT, kind: "tasks", tasks: [minorsSpec(key)], by: "plan", points: given }])).toMatchObject({ fixed: 1, left: 4 });
    expect(await settledPoints()).toEqual([
      [fixed.id, "closed", null],
      [rejected.id, "open", "not valid"],
      [leftOpen.id, "open", "needs the owner"],
      [noted.id, "open", "out of scope"],
      [unmentioned.id, "open", null],
    ]);
  });

  test("a minors task that reported in prose closes none of its points", async () => {
    await recordWavePoints(view, []);
    const [point] = await planPoints(store);
    const key = `minors-${id.slice(0, 8)}`;
    const prose = { type: "message", timestamp: AT, message: { role: "assistant", content: [{ type: "text", text: `Handoff\nleft ${point.id}: not valid\nOpen points: none` }], stopReason: "stop" } };
    const merged = wave({ id, repo, plan: store, tasks: [await doneMinorsTask(key, [prose])] });
    await recordWavePoints(merged, [{ at: AT, kind: "tasks", tasks: [minorsSpec(key)], by: "plan", points: [point.id] }]);
    expect((await settledPoints())[0]).toEqual([point.id, "open", null]);
  });

  test("the further lines of a point's text stay within its item of the minors task's request", async () => {
    const next = await storeWave("p/next", "2025-01-01T00:00:01.000Z");
    await recordWavePoints({ ...view, minors: [{ ...findings[0], text: "claim\n\nFix: one line" }] }, []);
    const added = (await readWave(next)).events.flatMap((event) => (event.kind === "tasks" ? event.tasks : []));
    expect(added).toMatchObject([{ request: expect.stringContaining("claim\n\n  Fix: one line (wave ") }]);
  });

  test("the closing task takes up the points a carried task of the same wave did not answer, not those it answered", async () => {
    await recordWavePoints(view, []);
    await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
    const [answered, unanswered] = await planPoints(store);
    const lastId = await storeWave("p/last", "2025-01-01T00:00:01.000Z", "reviewing");
    const key = `minors-${id.slice(0, 8)}`;
    const { taskId } = await doneMinorsTask(key, [handOverEntry({ findings: [{ finding: answered.id, answer: "rejected", reason: "not valid" }] }), stateEntry("done")]);
    await appendWaveEvent(lastId, { kind: "tasks", tasks: [{ ...minorsSpec(key), id: taskId }], by: "plan", points: [answered.id, unanswered.id] });
    await appendWaveEvent(lastId, { kind: "task", key, taskId, sessionId: `session-${taskId}` });
    const closing = await closingMinorsTask((await readWave(lastId)).fold, []);
    expect(closing?.events).toMatchObject([{ closing: true, points: [unanswered.id] }]);
  });

  test("a point a carried task left unanswered closes when the closing task answers it fixed", async () => {
    await recordWavePoints(view, []);
    const [point] = await planPoints(store);
    const carriedKey = "minors-carried";
    const closingKey = `minors-${id.slice(0, 8)}`;
    const fixedHandOver = handOverEntry({ findings: [{ finding: point.id, answer: "fixed", reason: "done" }] });
    const merged = wave({ id, repo, plan: store, tasks: [await doneMinorsTask(carriedKey, []), await doneMinorsTask(closingKey, [fixedHandOver])] });
    const events: WaveEvent[] = [
      { at: AT, kind: "tasks", tasks: [minorsSpec(carriedKey)], by: "plan", points: [point.id] },
      { at: AT, kind: "tasks", tasks: [minorsSpec(closingKey)], by: "plan", points: [point.id], closing: true },
    ];

    expect(await recordWavePoints(merged, events)).toMatchObject({ fixed: 1, left: 0 });
    expect((await settledPoints())[0]).toEqual([point.id, "closed", null]);
  });

  test("a merged wave settles exactly the points its done minors tasks were given", async () => {
    const earlier = wave({ id, repo, plan: store, tasks: [waveTask("a", "done")], minors: [...findings.slice(0, 2), { round: 1, file: "src/b.ts", line: 2, text: "third", task: "a" }] });
    await recordWavePoints(earlier, []);
    const [fixed, left, untouched] = await planPoints(store);
    const mergedId = await storeWave("p/w2", "2025-01-01T00:00:01.000Z");
    const carriedKey = `minors-${id.slice(0, 8)}`;
    const closingKey = `minors-${mergedId.slice(0, 8)}`;
    const own = { id: pointId(mergedId, { task: carriedKey, kind: "minor", file: "src/d.ts", line: 4, text: "own" }) };
    const merged = wave({
      id: mergedId,
      repo,
      tag: "p/w2",
      plan: store,
      tasks: [
        await doneMinorsTask(carriedKey, [handOverEntry({ findings: [{ finding: fixed.id, answer: "fixed", reason: "done" }] })]),
        await doneMinorsTask(closingKey, [handOverEntry({ findings: [{ finding: own.id, answer: "fixed", reason: "done" }] })]),
      ],
      minors: [{ round: 1, file: "src/d.ts", line: 4, text: "own", task: carriedKey }],
      notes: [{ kind: "left", text: "not valid", task: carriedKey, point: left.id }],
    });
    const events: WaveEvent[] = [
      { at: AT, kind: "tasks", tasks: [minorsSpec(carriedKey)], by: "plan", points: [fixed.id, left.id] },
      { at: AT, kind: "tasks", tasks: [minorsSpec(closingKey)], by: "plan", points: [own.id], closing: true },
    ];

    expect(await recordWavePoints(merged, events)).toEqual({ fixed: 2, left: 1, open: 0, planOpen: 2 });
    const settled = new Map((await planPoints(store)).map((point) => [point.id, [point.state, point.why]]));
    expect([fixed, left, untouched, own].map((point) => settled.get(point.id))).toEqual([["closed", null], ["open", "not valid"], ["open", null], ["closed", null]]);
  });
});

test("a store without a plan record keeps no points", async () => {
  const repo = makeRepo();
  const { plan: store } = await startPlanStore(repo);
  const id = wave().id;
  await createWave({ id, repo, tag: "p/w1", plan: store, title: "feat: w", request: "r", branch: "main-p-w1", target: "main", base: "abc", origin: null, createdAt: AT, overrides: {} });
  const view = wave({ id, plan: store, tasks: withMinors(), minors: findings.slice(0, 1) });
  expect(await recordWavePoints(view, [])).toEqual({ fixed: 0, left: 0, open: 1, planOpen: 0 });
  expect(await planPoints(store)).toEqual([]);
  expect(await (await openBrainstorm(repo)).logs.point.state()).toEqual([]);
});
