/** A plan's list of points (`plan-points.ts`): a wave's points, the list in the memory-store under the case's root, `points.close`. */
import { beforeEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { openBrainstorm } from "./brainstorm.ts";
import { callAction } from "../core.ts";
import { commitSettings, expectError } from "../base/base-test-kit.ts";
import { approvedPlanStore, fakeRecord, makeRepo, startPlanStore, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { writeTask } from "../task/tasks.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { pointId, planPoints, recordWavePoints, wavePoints, type Point } from "./plan-points.ts";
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

  test("a point named as left in the closing message stays open with its why, as one of an older left note does", async () => {
    await recordWavePoints(wave({ id, repo, plan: store, tasks: [waveTask("a", "done")], minors: findings }), []);
    const [inLine, inNote, fixed, ungiven] = await planPoints(store);
    const key = `minors-${id.slice(0, 8)}`;
    const record = fakeRecord(crypto.randomUUID(), repo);
    await writeTask(record);
    const report = `Handoff\n- left ${inLine.id}: not valid\nleft ffffffff: unknown\nleft ${ungiven.id}: not given`;
    writeSession(record, [
      { type: "session", version: 3, id: record.sessionId, cwd: repo },
      { type: "message", timestamp: AT, message: { role: "assistant", content: [{ type: "text", text: report }], stopReason: "stop" } },
    ]);
    const merged = wave({
      id,
      repo,
      plan: store,
      tasks: [{ ...waveTask(key, "done"), taskId: record.id }],
      notes: [{ kind: "left", text: "too large", task: key, point: inNote.id }],
    });
    const events: WaveEvent[] = [{ at: AT, kind: "tasks", tasks: [minorsSpec(key)], by: "plan", points: [inLine.id, inNote.id, fixed.id] }];

    expect(await recordWavePoints(merged, events)).toMatchObject({ fixed: 1, left: 2 });
    const settled = (await planPoints(store)).map((point) => [point.id, point.state, point.why]);
    expect(settled).toEqual([[inLine.id, "open", "not valid"], [inNote.id, "open", "too large"], [fixed.id, "closed", null], [ungiven.id, "open", null]]);
  });

  const leftLines: ((id: string) => string)[] = [
    (id) => `- \`left ${id}: not valid\``,
    (id) => `**left ${id}**: not valid`,
    (id) => `- left \`${id}\`: not valid`,
    (id) => `* **left ${id}: not valid**`,
  ];
  for (const leftLine of leftLines) {
    test(`a closing line written as ${leftLine("<id>")} keeps its point open with the why`, async () => {
      await recordWavePoints(wave({ id, repo, plan: store, tasks: [waveTask("a", "done")], minors: findings }), []);
      const [point] = await planPoints(store);
      const key = `minors-${id.slice(0, 8)}`;
      const record = fakeRecord(crypto.randomUUID(), repo);
      await writeTask(record);
      writeSession(record, [
        { type: "session", version: 3, id: record.sessionId, cwd: repo },
        { type: "message", timestamp: AT, message: { role: "assistant", content: [{ type: "text", text: `Handoff\n${leftLine(point.id)}` }], stopReason: "stop" } },
      ]);
      const merged = wave({ id, repo, plan: store, tasks: [{ ...waveTask(key, "done"), taskId: record.id }] });

      await recordWavePoints(merged, [{ at: AT, kind: "tasks", tasks: [minorsSpec(key)], by: "plan", points: [point.id] }]);
      expect((await planPoints(store))[0]).toMatchObject({ state: "open", why: "not valid" });
    });
  }

  test("a merged wave settles exactly the points its done minors tasks were given", async () => {
    const earlier = wave({ id, repo, plan: store, tasks: [waveTask("a", "done")], minors: [...findings.slice(0, 2), { round: 1, file: "src/b.ts", line: 2, text: "third", task: "a" }] });
    await recordWavePoints(earlier, []);
    const [fixed, left, untouched] = await planPoints(store);
    const mergedId = await storeWave("p/w2", "2025-01-01T00:00:01.000Z");
    const carriedKey = `minors-${id.slice(0, 8)}`;
    const closingKey = `minors-${mergedId.slice(0, 8)}`;
    const merged = wave({
      id: mergedId,
      repo,
      tag: "p/w2",
      plan: store,
      tasks: [waveTask(carriedKey, "done"), waveTask(closingKey, "done")],
      minors: [{ round: 1, file: "src/d.ts", line: 4, text: "own", task: carriedKey }],
      notes: [{ kind: "left", text: "not valid", task: carriedKey, point: left.id }],
    });
    const [own] = wavePoints(merged, []);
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
