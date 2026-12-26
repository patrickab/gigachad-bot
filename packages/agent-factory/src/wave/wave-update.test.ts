/** A declared wave adjusted (`wave-update.ts`): `tasks.update` and `waves.update`, over `core-test-kit.ts`. */
import { describe, expect, setSystemTime, test } from "bun:test";
import { rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { handOver, launchSpec } from "./wave-update.ts";
import { expectError, RUN, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, fakeRecord, makeRepo, messagesTaken, runnerHolding, TASK_ENTRY, useCoreFixture, writeSession, writeRestingTask } from "../task/core-test-kit.ts";
import { writeTask, type TaskRecord } from "../task/tasks.ts";
import type { FactoryErrorCode } from "../base/util.ts";
import type { WaveTaskEntry } from "./wave-record.ts";
import { liveWaveRunners, waveLockPath, appendWaveEvent, createWave, readWave, RECENT_WAVES_MS } from "./wave-store.ts";
import { beforePlanRecordsLock, editGoal } from "./wave-test-kit.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";
import type { WaveDeclaration, WaveReason, WaveStage, WaveView } from "../answers.ts";

const agents = useInProcessAgents();
useCoreFixture();

const spec = (key: string, after: string[] = []) => ({ key, title: `feat: Task ${key}`, request: `do ${key}`, after, id: crypto.randomUUID() });
const taskOf = (wave: WaveView, key: string) => wave.tasks.find((task) => task.key === key);
type Updated = { wave: WaveView; key: string; changed: boolean; told: boolean; request?: string };
const unitTest = (file: string) => ({ file, kind: "lasting" as const, proves: "a answers when it runs" });
const structured = (key: string) => ({ key, title: `feat: Task ${key}`, change: `CHANGE-${key}`, contracts: [{ name: "api" }], tests: [unitTest("src/old.test.ts")], after: [], id: crypto.randomUUID() });
const renderingOf = async (id: string, key: string) => ((await callAction("waves.get", { id })) as { wave: { tasks: { key: string; request: string }[] } }).wave.tasks.find((task) => task.key === key)?.request;
const update = async (params: Record<string, unknown>) => (await callAction("tasks.update", params)) as Updated;

/** A wave written directly, no runner; the tasks `started` get records and `task` events. */
async function writtenWave(n: number, tasks: WaveTaskEntry[], started: string[] = [], declared: Partial<WaveDeclaration> = {}): Promise<{ id: string; ids: Map<string, string> }> {
  const repo = makeRepo(true, `repo-${n}`);
  const id = `50000000-${RUN}-4000-8000-00000000000${n}`;
  await createWave({ id, repo, tag: `plan/w${n}`, plan: null, title: "feat: Wave", request: "review it", branch: `main-plan-w${n}`, target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, ...declared });
  const ids = new Map(tasks.map((task, index) => [task.key, `7${n}${index}00000-${RUN}-4000-8000-000000000000`]));
  await appendWaveEvent(id, { kind: "tasks", tasks: tasks.map((task) => ({ ...task, id: ids.get(task.key) as string })) });
  for (const key of started) {
    const record = { ...fakeRecord(ids.get(key) as string, repo), title: `feat: Task ${key}`, wave: id };
    await writeTask(record);
    await appendWaveEvent(id, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
  }
  return { id, ids };
}

/** A live stand-in of the wave's runner; resolves with the function that ends it. */
async function fakeRunner(id: string): Promise<() => Promise<void>> {
  const end = join(caseDir, "runner-end");
  const child = await runnerHolding(waveLockPath(id), id, { ...process.env, FAKE_RUNNER_END: end });
  await until(async () => (await liveWaveRunners(id)).length === 1);
  return async () => {
    writeFileSync(end, "");
    await child.exited;
  };
}

describe("tasks.update", () => {
  test("a pending task changes; a started, launching or recorded one and a task of an ended wave are refused", async () => {
    const { id, ids } = await writtenWave(1, [spec("p"), spec("q"), spec("s"), spec("l"), spec("r")], ["s"]);
    const of = (key: string) => ids.get(key) as string;
    // A live runner holds the wave: the poke after a change starts nothing.
    const end = await fakeRunner(id);
    try {
      expect(await launchSpec(id, "l", [])).toMatchObject({ key: "l" });
      // A record under its declared id without a `task` event: a runner died between the launch and the event.
      await writeTask({ ...fakeRecord(of("r"), (await readWave(id)).declaration.repo), title: "feat: Task r", wave: id });
      const changed = await update({ id: of("p").slice(0, 8), title: "feat: Task P", request: "do P", after: ["q"] });
      expect(changed.changed).toBe(true);
      expect(taskOf(changed.wave, "p")).toMatchObject({ title: "feat: Task P", after: ["q"] });
      expect((await update({ id: of("p"), title: "feat: Task P" })).changed).toBe(false);
      for (const key of ["s", "l", "r"]) await expectError(update({ id: of(key), request: "r" }), "refused");
    } finally {
      await end();
    }
    await appendWaveEvent(id, { kind: "stage", stage: "merged", reason: null });
    await expectError(update({ id: of("q"), request: "r" }), "refused");
    await expectError(callAction("waves.update", { id, request: "r" }), "refused");
  });
});

describe("tasks.update of the order of tasks sharing a file", () => {
  test("taking the order from two open tasks is refused and changes nothing; from a done one it is accepted", async () => {
    const files = ["src/x.ts"];
    const { id, ids } = await writtenWave(8, [{ ...spec("a"), files }, { ...spec("p", ["a"]), files }, spec("m", ["p"]), { ...spec("q", ["m"]), files }]);
    const { repo } = (await readWave(id)).declaration;
    const { sessionId } = await writeRestingTask(repo, "done", { id: ids.get("a") as string, wave: id });
    await appendWaveEvent(id, { kind: "task", key: "a", taskId: ids.get("a") as string, sessionId });
    const end = await fakeRunner(id);
    try {
      const { events } = await readWave(id);
      // Also through a task between them that names no file.
      for (const key of ["q", "m"]) await expectError(update({ wave: id, key, title: "feat: Other", after: [] }), "refused");
      expect((await readWave(id)).events).toEqual(events);
      expect((await update({ wave: id, key: "p", after: [] })).changed).toBe(true);
      expect((await update({ wave: id, key: "q", after: ["p"] })).changed).toBe(true);
    } finally {
      await end();
    }
  });
});

describe("tasks.update of a pending task's files", () => {
  test("replaced whole and read again; an overlap without an order, a started task and a bad list are refused", async () => {
    const tasks = [{ ...spec("a"), files: ["src/a.ts"] }, { ...spec("b"), files: ["src/b.ts"] }, spec("s")];
    const { id } = await writtenWave(9, tasks, ["s"]);
    const end = await fakeRunner(id);
    try {
      expect((await update({ wave: id, key: "a", files: ["src/a.ts", "lib/"] })).changed).toBe(true);
      expect((await readWave(id)).fold.tasks[0]?.files).toEqual(["src/a.ts", "lib/"]);
      expect((await update({ wave: id, key: "a", files: ["src/a.ts", "lib/"] })).changed).toBe(false);
      await expectError(update({ wave: id, key: "b", files: ["lib/x.ts"] }), "refused");
      await expectError(update({ wave: id, key: "b", files: [" "] }), "invalid");
      await expectError(update({ wave: id, key: "s", files: ["src/s.ts"] }), "refused");
      expect((await readWave(id)).fold.tasks[1]?.files).toEqual(["src/b.ts"]);
    } finally {
      await end();
    }
  });
});

describe("tasks.update of a started task", () => {
  const OLD_REQUEST = "KEEP-LINE\nOLD-LINE\nLAST-LINE";
  const NEW_REQUEST = "KEEP-LINE\nNEW-LINE\nLAST-LINE";

  const requestOf = async (id: string) => ((await callAction("waves.get", { id })) as { wave: { tasks: { key: string; request: string }[] } }).wave.tasks.find((task) => task.key === "s")?.request;

  /** A building wave whose task `s` is a blocked coder's (it takes a message through a new runner). */
  async function startedTaskWave(n: number, task: WaveTaskEntry = { ...spec("s"), request: OLD_REQUEST }): Promise<{ id: string; record: TaskRecord }> {
    const { id, ids } = await writtenWave(n, [task]);
    const { repo } = (await readWave(id)).declaration;
    const record = await writeRestingTask(repo, "blocked", { id: ids.get("s") as string, wave: id });
    await appendWaveEvent(id, { kind: "task", key: "s", taskId: record.id, sessionId: record.sessionId });
    await appendWaveEvent(id, { kind: "stage", stage: "building", reason: null });
    return { id, record };
  }

  test("its coder is told only the changed parts and the wave stores the new request; the same request again tells nothing", async () => {
    agents.isolated();
    const { id, record } = await startedTaskWave(1);
    const told = await update({ id: record.id, request: NEW_REQUEST });
    expect([told.changed, told.told]).toEqual([true, true]);
    expect(await requestOf(id)).toBe(NEW_REQUEST);
    const toldMessages = async () => (await messagesTaken(record)).filter((message) => message.includes("NEW-LINE"));
    await until(async () => (await toldMessages()).length > 0);
    const [message] = await toldMessages();
    expect([message.includes("OLD-LINE"), message.includes("KEEP-LINE")]).toEqual([true, false]);
    const again = await update({ wave: id, key: "s", request: NEW_REQUEST });
    expect([again.changed, again.told]).toEqual([false, false]);
    expect(await toldMessages()).toHaveLength(1);
  }, 30_000);

  test("a title, a done task and a wave that left building are refused and leave the request", async () => {
    const cases: [string, (id: string, record: TaskRecord) => Promise<unknown>, Record<string, unknown>][] = [
      ["title", async () => {}, { title: "feat: Other", request: NEW_REQUEST }],
      ["done", async (_id, record) => writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:00.000Z", data: { state: "done", round: 1, reason: "merged" } }]), { request: NEW_REQUEST }],
      ["reviewing", (id) => appendWaveEvent(id, { kind: "stage", stage: "reviewing", reason: null }), { request: NEW_REQUEST }],
    ];
    for (const [index, [name, arrange, params]] of cases.entries()) {
      const { id, record } = await startedTaskWave(2 + index);
      await arrange(id, record);
      await expectError(update({ id: record.id, ...params }), "refused");
      expect(await requestOf(id), name).toBe(OLD_REQUEST);
    }
  }, 60_000);

  test("a structured task's new change is told to its coder and stored; a title is refused", async () => {
    agents.isolated();
    const { id, record } = await startedTaskWave(6, structured("s"));
    const told = await update({ id: record.id, change: "NEW-CHANGE" });
    expect([told.changed, told.told]).toEqual([true, true]);
    expect(await renderingOf(id, "s")).toContain("NEW-CHANGE");
    await until(async () => (await messagesTaken(record)).some((message) => message.includes("NEW-CHANGE")));
    await expectError(update({ id: record.id, title: "feat: Other" }), "refused");
  }, 30_000);
});

describe("tasks.update of a pending structured task", () => {
  test("body fields change by kind; the same values change nothing; a wrong field or body is invalid", async () => {
    const { id } = await writtenWave(7, [structured("st"), spec("tx")]);
    const newTests = [unitTest("src/new.test.ts")];
    const changed = await update({ wave: id, key: "st", tests: newTests });
    expect(changed.changed).toBe(true);
    expect(changed.request).toContain("src/new.test.ts");
    expect(await renderingOf(id, "st")).toContain("src/new.test.ts");
    expect((await readWave(id)).fold.tasks.find((task) => task.key === "st")).toMatchObject({ change: "CHANGE-st" });
    expect((await update({ wave: id, key: "st", tests: newTests })).changed).toBe(false);
    const before = [await renderingOf(id, "st"), await renderingOf(id, "tx")];
    const refusals: Record<string, unknown>[] = [
      { key: "st", request: "do it" },
      { key: "st", tests: [{ ...unitTest("src/x.test.ts"), proves: undefined }] },
      { key: "tx", change: "a change" },
    ];
    for (const params of refusals) await expectError(update({ wave: id, ...params }), "invalid");
    expect([await renderingOf(id, "st"), await renderingOf(id, "tx")]).toEqual(before);
  });
});

describe("tasks.update by wave and key", () => {
  test("names the task as its id does; any other way of naming it is invalid", async () => {
    const { id, ids } = await writtenWave(2, [spec("p"), spec("q"), spec("s")], ["s"]);
    const wave = id.slice(0, 8);
    const updateCount = async () => (await readWave(id)).events.filter((event) => event.kind === "update").length;
    const end = await fakeRunner(id);
    try {
      const changed = await update({ wave, key: "p", title: "feat: Task P", after: ["q"] });
      expect([changed.changed, changed.key]).toEqual([true, "p"]);
      expect(taskOf(changed.wave, "p")).toMatchObject({ title: "feat: Task P", after: ["q"] });
      expect((await update({ wave, key: "p", title: "feat: Task P", after: ["q"] })).changed).toBe(false);
      const refusals: [Record<string, unknown>, FactoryErrorCode][] = [
        [{ wave, key: "s", request: "r" }, "refused"],
        [{ wave, key: "nope", request: "r" }, "not_found"],
        [{ wave: "ffffffff", key: "p", request: "r" }, "not_found"],
        [{ request: "r" }, "invalid"],
        [{ wave, request: "r" }, "invalid"],
        [{ key: "p", request: "r" }, "invalid"],
        [{ id: ids.get("p"), wave, key: "p", request: "r" }, "invalid"],
      ];
      const updatesBefore = await updateCount();
      for (const [params, code] of refusals) await expectError(update(params), code);
      expect(await updateCount()).toBe(updatesBefore);
    } finally {
      await end();
    }
  });

  test("a decision by wave and key answers the notice a decision by id answers", async () => {
    const origin = `plan-decide-${RUN}`;
    const { id, ids } = await writtenWave(3, [spec("a"), spec("b")]);
    await appendWaveEvent(id, { kind: "stage", stage: "blocked", reason: "rejected" });
    const byId = await callFactoryTool({ action: "tasks.update", id: ids.get("a"), request: "do A" }, "supervisor", { origin });
    const byKey = await callFactoryTool({ action: "tasks.update", wave: id, key: "b", request: "do B" }, "supervisor", { origin });
    expect(byId.card).toMatchObject({ kind: "decision", answers: expect.any(String) });
    expect(byKey.card).toMatchObject({ kind: "decision", answers: (byId.card as { answers: string }).answers });
  });
});

describe("waves.update", () => {
  test("specifications replace the wave's link to the plan's specifications without a stage change; unknown ids and a wave without a plan are refused", async () => {
    const specification = (title: string) => ({ title: `feat: ${title}`, requirements: [`${title} works`] });
    const { plan: { plan }, specificationIds: [a, b] } = await approvedPlanStore(makeRepo(true, "repo-specifications"), [specification("a"), specification("b")]);
    const { id } = await writtenWave(4, [spec("p")], [], { plan, specifications: [a] });
    const stage = (await readWave(id)).fold.stage;
    const updateSpecifications = async (specifications: string[]) => (await callAction("waves.update", { id, specifications })) as { wave: WaveView; changed: boolean };

    const first = await updateSpecifications([b]);
    expect(first.changed).toBe(true);
    expect(first.wave.specifications).toEqual([b]);
    expect(first.wave.stage).toBe(stage);
    expect(first.wave.updates.at(-1)?.fields).toContain("specifications");
    expect((await updateSpecifications([b])).changed).toBe(false);
    expect((await updateSpecifications([])).wave.specifications ?? []).toEqual([]);
    await expectError(updateSpecifications(["nope"]), "invalid");
    const { id: withoutPlan } = await writtenWave(5, [spec("p")]);
    await expectError(callAction("waves.update", { id: withoutPlan, specifications: [a] }), "refused");
  });

  test("a goal that left the plan before the lock is taken is refused, and the wave keeps its goals", async () => {
    const specification = (title: string) => ({ title: `feat: ${title}`, requirements: [`${title} works`] });
    const repo = makeRepo(true, "repo-moved-goal");
    const { plan: { plan }, specificationIds: [a, moved] } = await approvedPlanStore(repo, [specification("a"), specification("b")]);
    const { id } = await writtenWave(6, [spec("p")], [], { plan, specifications: [a!] });
    const asked = beforePlanRecordsLock(() => editGoal(repo, moved!, { plan_name: "other" }));
    try {
      await expectError(callAction("waves.update", { id, specifications: [a, moved] }), "invalid");
    } finally {
      asked.restore();
    }
    expect((await readWave(id)).fold.specifications).toEqual([a!]);
  });

  test("replaces title and reviewer instructions, an event shown by waves.get; nothing changed without one", async () => {
    const { id } = await writtenWave(4, [spec("a")]);
    await expectError(callAction("waves.update", { id }), "invalid");
    const { wave, changed } = (await callAction("waves.update", { id, title: "feat: Wave two", request: "check the docs too" })) as { wave: WaveView; changed: boolean };
    expect([changed, wave.title, wave.request]).toEqual([true, "feat: Wave two", "check the docs too"]);
    expect(wave.updates).toEqual([{ at: expect.any(String), key: null, fields: ["title", "request"] }]);
    expect(((await callAction("waves.update", { id, title: "feat: Wave two" })) as { changed: boolean }).changed).toBe(false);
    expect((await readWave(id)).declaration.request).toBe("review it");
  });
});

describe("handOver", () => {
  const pendingTasks = [
    { name: "request of a pending task", task: spec("to"), field: "request", body: "do to" },
    { name: "change of a pending structured task", task: structured("to"), field: "change", body: "CHANGE-to" },
  ];
  for (const [index, { name, task, field, body }] of pendingTasks.entries()) {
    test(`a handover is appended to the ${name}; its tests stay`, async () => {
      const { id, ids } = await writtenWave(5 + index, [spec("from"), task], ["from"]);
      const storedTask = async () => (await readWave(id)).fold.tasks.find((each) => each.key === "to") as Record<string, unknown>;
      const { tests } = await storedTask();
      await handOver(id, ids.get("from") as string, "to", "keep the old name");
      const after = await storedTask();
      expect(after[field]).toStartWith(`${body}\n\n`);
      expect(after[field]).toContain("keep the old name");
      expect(await renderingOf(id, "to")).toContain("keep the old name");
      expect(after.tests).toEqual(tests);
    });
  }

  const requestOf = async (id: string, key: string) => {
    const task = (await readWave(id)).fold.tasks.find((each) => each.key === key);
    return task !== undefined && "request" in task ? task.request : undefined;
  };

  test("two handovers sent together to one pending task are both in its body", async () => {
    const { id, ids } = await writtenWave(7, [spec("a"), spec("b"), spec("to")], ["a", "b"]);
    await Promise.all(["a", "b"].map((from) => handOver(id, ids.get(from) as string, "to", `FROM-${from}`)));
    const request = await requestOf(id, "to");
    for (const part of ["do to", "FROM-a", "FROM-b"]) expect(request).toContain(part);
  });

  test("a later update replaces the text, its handovers included", async () => {
    const { id, ids } = await writtenWave(8, [spec("a"), spec("to")], ["a"]);
    await handOver(id, ids.get("a") as string, "to", "FROM-a");
    await update({ wave: id, key: "to", request: "NEW" });
    expect(await requestOf(id, "to")).toBe("NEW");
  });
});

describe("waves.update with a goal", () => {
  type WaveUpdated = { wave: WaveView; changed: boolean };
  const updateWave = async (params: Record<string, unknown>) => (await callAction("waves.update", params)) as WaveUpdated;
  let count = 0;

  /** An orchestrated wave written directly (goal `G0`, or none), started unless `after` names a wave. */
  async function orchestratedWave(goal: string | undefined, after?: string[]): Promise<string> {
    count += 1;
    const id = `51000000-${RUN}-4000-8000-${String(count).padStart(12, "0")}`;
    const repo = makeRepo(true, `repo-goal-${count}`);
    await createWave({ id, repo, tag: `plan/goal${count}`, plan: null, title: "feat: Wave", request: "review it", branch: `main-goal-${count}`, target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, goal, after });
    return id;
  }

  /** Runs `call` while a stand-in runner holds the wave, so the poke starts nothing. */
  async function held<T>(id: string, call: () => Promise<T>): Promise<T> {
    const end = await fakeRunner(id);
    try {
      return await call();
    } finally {
      await end();
      rmSync(join(caseDir, "runner-end"), { force: true });
    }
  }

  const events = async (id: string) => (await readWave(id)).events;

  test("a started wave returns to orchestrating; a reviewing or closed one refuses", async () => {
    const returning: [WaveStage, WaveReason | null][] = [["building", null], ["blocked", "rejected"], ["blocked", "infra"]];
    for (const [stage, reason] of returning) {
      const id = await orchestratedWave("G0");
      await appendWaveEvent(id, { kind: "stage", stage, reason });
      const result = await held(id, () => updateWave({ id, goal: "G1" }));
      expect(result.changed).toBe(true);
      expect(result.wave).toMatchObject({ goal: "G1", stage: "orchestrating" });
      expect((await events(id)).slice(-2)).toMatchObject([{ kind: "update", goal: "G1" }, { kind: "stage", stage: "orchestrating" }]);
    }

    const orchestrating = await orchestratedWave("G0");
    const result = await held(orchestrating, () => updateWave({ id: orchestrating, goal: "G1" }));
    expect(result.changed).toBe(true);
    expect(result.wave.goal).toBe("G1");
    expect((await events(orchestrating)).filter((event) => event.kind === "stage")).toEqual([]);

    const closing: WaveStage[] = ["reviewing", "merging", "merged", "cancelled"];
    for (const stage of closing) {
      const id = await orchestratedWave("G0");
      await appendWaveEvent(id, { kind: "stage", stage, reason: null });
      const before = await events(id);
      await expectError(updateWave({ id, goal: "G1" }), "refused");
      await expectError(updateWave({ id, goal: "G1", title: "feat: Other" }), "refused");
      expect(await events(id)).toEqual(before);
    }
  });

  test("a wave with tasks refuses, a queued one keeps its stage, the same goal changes nothing", async () => {
    const withTasks = await orchestratedWave(undefined);
    const before = await events(withTasks);
    await expectError(updateWave({ id: withTasks, goal: "G1" }), "refused");
    expect(await events(withTasks)).toEqual(before);

    const queued = await orchestratedWave("G0", [withTasks]);
    const result = await held(queued, () => updateWave({ id: queued, goal: "G1" }));
    expect(result.changed).toBe(true);
    expect(result.wave).toMatchObject({ goal: "G1", stage: "queued" });

    const same = await orchestratedWave("G0");
    const sameBefore = await events(same);
    expect((await updateWave({ id: same, goal: "G0" })).changed).toBe(false);
    expect(await events(same)).toEqual(sameBefore);

    await expectError(updateWave({ id: same, goal: "" }), "invalid");
  });
});

describe("waves.update with after", () => {
  type WaveUpdated = { wave: WaveView; changed: boolean };
  const updateWave = async (params: Record<string, unknown>) => (await callAction("waves.update", params)) as WaveUpdated;
  const events = async (id: string) => (await readWave(id)).events;
  let count = 0;

  /** Waves written directly into one repository and target `main`. */
  function sharedRepo() {
    const repo = makeRepo(true, `repo-order-${count}`);
    /** A wave tagged `plan/order<n>`: orchestrated with `goal`, else declared with `tasks` (the keys `started` have records). */
    return async (options: { goal?: string; after?: string[]; tasks?: (ReturnType<typeof spec> & { files?: string[] })[]; started?: string[] }): Promise<{ id: string; tag: string }> => {
      count += 1;
      const id = `${String(count).padStart(8, "5")}-${RUN}-4000-8000-000000000052`;
      const tag = `plan/order${count}`;
      await createWave({ id, repo, tag, plan: null, title: "feat: Wave", request: "review it", branch: `main-order-${count}`, target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, goal: options.goal, after: options.after });
      const tasks = (options.tasks ?? []).map((task, index) => ({ ...task, id: `7${String(count).padStart(3, "0")}${index}000-${RUN}-4000-8000-000000000000` }));
      if (tasks.length > 0) await appendWaveEvent(id, { kind: "tasks", tasks });
      for (const key of options.started ?? []) {
        const task = tasks.find((candidate) => candidate.key === key)!;
        await writeTask({ ...fakeRecord(task.id, repo), title: task.title, wave: id });
        await appendWaveEvent(id, { kind: "task", key, taskId: task.id, sessionId: task.id });
      }
      return { id, tag };
    };
  }

  /** Runs `call` while a stand-in runner holds the wave, so the poke starts nothing. */
  async function held<T>(id: string, call: () => Promise<T>): Promise<T> {
    const end = await fakeRunner(id);
    try {
      return await call();
    } finally {
      await end();
      rmSync(join(caseDir, "runner-end"), { force: true });
    }
  }

  test("a wave without a started task is queued after other waves; invalid names and started or ended waves refuse", async () => {
    const wave = sharedRepo();
    const other = await wave({ tasks: [spec("x")] });
    const orchestrated = await wave({ goal: "G0" });
    const building = await wave({ tasks: [spec("a"), spec("b")] });
    const orderings = [
      { id: orchestrated.id, after: [other.tag] },
      { id: building.id, after: [other.id.slice(0, 8)] },
    ];
    for (const { id, after } of orderings) {
      const result = await held(id, () => updateWave({ id, after }));
      expect(result.changed).toBe(true);
      expect(result.wave).toMatchObject({ stage: "queued", after: [other.id] });
      expect((await events(id)).at(-1)).toMatchObject({ kind: "update", after: [other.id] });
    }
    const before = await events(building.id);
    expect((await held(building.id, () => updateWave({ id: building.id, after: [other.id] }))).changed).toBe(false);
    expect(await events(building.id)).toEqual(before);
    const cleared = await held(building.id, () => updateWave({ id: building.id, after: [] }));
    expect(cleared.changed).toBe(true);
    expect(cleared.wave.after).toEqual([]);

    const started = await wave({ tasks: [spec("s")], started: ["s"] });
    const merged = await wave({ tasks: [spec("m")] });
    await appendWaveEvent(merged.id, { kind: "stage", stage: "merged", reason: null });
    for (const { id } of [started, merged]) {
      const unchanged = await events(id);
      await expectError(updateWave({ id, after: [other.tag] }), "refused");
      expect(await events(id)).toEqual(unchanged);
    }

    const cancelled = await wave({ tasks: [spec("c")] });
    await appendWaveEvent(cancelled.id, { kind: "stage", stage: "cancelled", reason: null });
    const target = await wave({ tasks: [spec("t")] });
    for (const after of [["nope"], [target.tag], [cancelled.tag]]) await expectError(updateWave({ id: target.id, after }), "invalid");
    const waiting = await wave({ tasks: [spec("y")], after: [target.id] });
    await expectError(updateWave({ id: target.id, after: [waiting.tag] }), "invalid");
  });

  test("after is refused for a wave that serves goals, and names waves of the wave's own plan only", async () => {
    const repo = makeRepo();
    const declare = async (plan: string | null, specifications: string[] = []) => {
      count += 1;
      const id = `${String(count).padStart(8, "5")}-${RUN}-4000-8000-000000000053`;
      await createWave({ id, repo, tag: `plan/order${count}`, plan, title: "feat: Wave", request: "review it", branch: `main-order-${count}`, target: "main", base: "abc", origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {}, specifications });
      return id;
    };
    const [fix, own, foreign, free, serving] = [await declare("repo/p"), await declare("repo/p"), await declare("repo/q"), await declare(null), await declare("repo/p", ["specification-1"])];
    for (const after of [[foreign], [free]]) await expectError(updateWave({ id: fix, after }), "invalid");
    expect((await held(fix, () => updateWave({ id: fix, after: [own] }))).wave.after).toEqual([own]);
    for (const after of [[own], []]) await expectError(updateWave({ id: serving, after }), "refused");
  });

  test("a wave that merged two days ago is accepted in after", async () => {
    const wave = sharedRepo();
    setSystemTime(new Date(Date.now() - 2 * RECENT_WAVES_MS));
    let merged: { id: string; tag: string };
    try {
      merged = await wave({ tasks: [spec("m")] });
      await appendWaveEvent(merged.id, { kind: "stage", stage: "merged", reason: null });
    } finally {
      setSystemTime();
    }
    const { id } = await wave({ tasks: [spec("a")] });
    const result = await held(id, () => updateWave({ id, after: [merged.tag] }));
    expect(result.wave.after).toEqual([merged.id]);
  });

  test("a goal with after leaves the wave queued", async () => {
    const wave = sharedRepo();
    const other = await wave({ tasks: [spec("x")] });
    const started = await wave({ goal: "G0" });
    await appendWaveEvent(started.id, { kind: "stage", stage: "building", reason: null });
    const result = await held(started.id, () => updateWave({ id: started.id, goal: "G1", after: [other.tag] }));
    expect(result.wave).toMatchObject({ goal: "G1", stage: "queued" });
    expect((await events(started.id)).at(-1)).toMatchObject({ kind: "update", goal: "G1", after: [other.id] });
  });
});
