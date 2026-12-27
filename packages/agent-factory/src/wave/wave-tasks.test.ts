import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { FactoryError } from "../core.ts";
import type { State, TaskRole, TaskView } from "../answers.ts";
import type { WaveEvent } from "./wave-record.ts";
import { allCancelled, passedReview, stackOf, strandedKeys, checkFileOverlaps, readyForReview, standstillOf, startableKeys, stuckKeys, unreachableKeys, validateTaskSpecs, waveTaskState } from "./wave-tasks.ts";
import { folded, read, spec, states } from "./wave-test-kit.ts";
import { restoreEnv } from "../base/base-test-kit.ts";
import { task as taskFixture } from "../views/view-fixtures.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-wave-tasks-test-")));
const savedEnv = { ...process.env };
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");

afterAll(() => {
  restoreEnv(savedEnv);
  rmSync(scratch, { recursive: true, force: true });
});

beforeEach(() => {
  rmSync(join(scratch, "agent"), { recursive: true, force: true });
});

describe("scheduling", () => {
  const fold = () => folded([spec("a"), spec("b"), spec("c", ["a", "b"]), spec("d", ["c"])], ["a", "b"]);

  test("waveTaskState: pending before start, running before the first state", async () => {
    const f = await fold();
    expect(f.tasks.map((task) => waveTaskState(task, states({ a: "blocked", d: "done" })))).toEqual(["blocked", "running", "pending", "pending"]);
  });

  test("startableKeys: unstarted tasks whose after tasks are all done", async () => {
    expect(startableKeys(await fold(), states({ a: "done", b: "running" }))).toEqual([]);
    expect(startableKeys(await fold(), states({ a: "done", b: "done" }))).toEqual(["c"]);
    expect(startableKeys(await folded([spec("a"), spec("b", ["a"]), spec("c")]), states({}))).toEqual(["a", "c"]);
  });

  test("unreachableKeys: unstarted tasks behind a cancelled one, directly or not", async () => {
    expect(unreachableKeys(await fold(), states({ a: "done", b: "running" }))).toEqual([]);
    expect(unreachableKeys(await fold(), states({ a: "cancelled", b: "done" }))).toEqual(["c", "d"]);
  });

  test("stuckKeys: unreachable tasks once nothing can start and no started task is active", async () => {
    // c and d wait behind the cancelled a; b still runs (or has no state yet): it may poke the wave, nothing is stuck yet.
    expect(stuckKeys(await fold(), states({ a: "cancelled", b: "running" }))).toEqual([]);
    expect(stuckKeys(await fold(), states({ a: "cancelled" }))).toEqual([]);
    expect(stuckKeys(await fold(), states({ a: "cancelled", b: null }))).toEqual([]);
    // Every started task rests: nothing will ever move the wave without the supervisor.
    expect(stuckKeys(await fold(), states({ a: "cancelled", b: "done" }))).toEqual(["c", "d"]);
    expect(stuckKeys(await fold(), states({ a: "cancelled", b: "blocked" }))).toEqual(["c", "d"]);
    // A task that can still start is no stuck wave: the runner starts it.
    const startable = await folded([spec("a"), spec("b", ["a"]), spec("c")], ["a"]);
    expect(stuckKeys(startable, states({ a: "cancelled" }))).toEqual([]);
    expect(stuckKeys(await fold(), states({ a: "done", b: "done" }))).toEqual([]);
  });

  describe("standstillOf", () => {
    const at = (minute: number) => `2026-01-01T00:0${minute}:00.000Z`;
    const resting = (state: State, over: Partial<TaskView> = {}) => taskFixture({ state, round: 1, running: false, at: at(1), ...over });
    const blocked = resting("blocked", { reason: "gates", at: at(2) });
    const working = resting("running", { running: true });
    const passed = resting("reviewing");
    const chain = [spec("a"), spec("b", ["a"])];
    const pair = [spec("a"), spec("b")];
    const passEvent = (key: string): WaveEvent => ({ at: at(1), kind: "task_pass", key, taskId: `id-${key}`, round: 1, tree: "tree", base: "abc" });
    const conflictEvent: WaveEvent = { at: at(1), kind: "conflict", phase: "sync", key: "a", head: "h", onto: "o", files: ["f"] };

    type Case = { tasks: ReturnType<typeof spec>[]; views: Record<string, TaskView>; events?: WaveEvent[]; hasOpenQuestion?: boolean };
    /** Judges a building wave whose tasks with a view are started. */
    const judge = async ({ tasks, views, events = [], hasOpenQuestion = false }: Case) => {
      const started = Object.keys(views).map((key): WaveEvent => ({ at: at(0), kind: "task", key, taskId: `id-${key}`, sessionId: `s-${key}` }));
      const fold = await read([{ at: at(0), kind: "tasks", tasks }, ...started, ...events]);
      const taskStates = states(Object.fromEntries(Object.entries(views).map(([key, view]) => [key, view.state])));
      return standstillOf(fold, taskStates, new Map(Object.entries(views)), hasOpenQuestion);
    };

    const standing: [string, Case, object][] = [
      ["a blocked task as the last one", { tasks: pair, views: { a: resting("done"), b: blocked } }, { cause: "task_blocked", tasks: ["b"], since: at(2) }],
      ["a stopped task", { tasks: pair, views: { a: resting("done"), b: resting("blocked", { reason: "stopped" }) } }, { cause: "task_stopped", tasks: ["b"] }],
      ["an interrupted task", { tasks: pair, views: { a: resting("done"), b: resting("running", { interrupted: true }) } }, { cause: "task_interrupted", tasks: ["b"] }],
      ["an interrupted task beside a blocked one", { tasks: pair, views: { a: blocked, b: resting("running", { interrupted: true }) } }, { cause: "task_interrupted", tasks: ["a", "b"] }],
      ["tasks behind a cancelled one", { tasks: [...chain, spec("c", ["b"])], views: { a: resting("cancelled") } }, { cause: "tasks_unreachable", tasks: ["b", "c"], since: at(1) }],
      ["a passed task held behind a blocked one", { tasks: chain, views: { a: blocked, b: passed }, events: [passEvent("b")] }, { cause: "task_blocked", tasks: ["a"] }],
      ["a blocked conflict task holding back a task without predecessors", { tasks: pair, views: { a: blocked }, events: [conflictEvent] }, { cause: "task_blocked", tasks: ["a"] }],
    ];
    test.each(standing)("%s: stands still", async (_name, wave, expected) => {
      expect(await judge(wave)).toMatchObject(expected);
    });

    const goingOn: [string, Case][] = [
      ["a task at work", { tasks: pair, views: { a: blocked, b: working } }],
      ["a blocked task whose runner lives", { tasks: [spec("a")], views: { a: { ...blocked, running: true } } }],
      ["a startable task", { tasks: pair, views: { a: blocked } }],
      ["a coder's open question", { tasks: pair, views: { a: blocked, b: resting("waiting_answer") } }],
      ["the orchestrator's open question", { tasks: [spec("a")], views: { a: blocked }, hasOpenQuestion: true }],
      ["a due review", { tasks: pair, views: { a: blocked, b: resting("reviewing") } }],
      ["a passed task due for its hand-over", { tasks: pair, views: { a: blocked, b: passed }, events: [passEvent("b")] }],
      ["a task whose cancelled predecessor makes the runner cancel it", { tasks: chain, views: { a: resting("cancelled"), b: passed }, events: [passEvent("b")] }],
      ["every task final", { tasks: pair, views: { a: resting("done"), b: resting("cancelled") } }],
      ["every task cancelled", { tasks: pair, views: { a: resting("cancelled"), b: resting("cancelled") } }],
      ["a conflict task at work", { tasks: pair, views: { a: working }, events: [conflictEvent] }],
      ["a stage other than building", { tasks: [spec("a")], views: { a: blocked }, events: [{ at: at(3), kind: "stage", stage: "blocked", reason: "infra" }] }],
    ];
    test.each(goingOn)("%s: no standstill", async (_name, wave) => {
      expect(await judge(wave)).toBeNull();
    });
  });

  test("stackOf: not-done tasks reached through after, predecessors first, each once", async () => {
    const wave = await folded([spec("a"), spec("b", ["a"]), spec("c", ["b"]), spec("d", ["a", "c"]), spec("e", ["nope"])], ["a", "b", "c", "d", "e"]);
    const cases: [Record<string, State>, string[][]][] = [
      [{}, [["a", "b"], ["a", "b", "c"], ["nope"]]],
      [{ a: "done" }, [["b"], ["b", "c"], ["nope"]]],
      [{ a: "done", b: "done" }, [[], ["c"], ["nope"]]],
      [{ a: "done", b: "cancelled" }, [["b"], ["b", "c"], ["nope"]]],
    ];
    for (const [given, expected] of cases) expect(["c", "d", "e"].map((key) => stackOf(wave, key, states(given)))).toEqual(expected);
    const cycle = await folded([spec("a", ["c"]), spec("b", ["a"]), spec("c", ["b"])]);
    expect(stackOf(cycle, "c", states({}))).toEqual(["a", "b"]);
  });

  test("passedReview: a task without a review of its own goes on with its last pass", async () => {
    const pass = (round: number): WaveEvent => ({ at: "t3", kind: "task_pass", key: "a", taskId: "id-a", round, tree: `t${round}`, base: "b" });
    const wave = (review: boolean, passes: WaveEvent[]) => read([{ at: "t1", kind: "tasks", tasks: [{ ...spec("a"), review }, spec("b", ["a"])] }, { at: "t2", kind: "task", key: "a", taskId: "id-a", sessionId: "s-a" }, ...passes]);
    const cases: [boolean, WaveEvent[], State, string | null][] = [
      [false, [pass(1), pass(2)], "merging", "t2"],
      [false, [pass(1)], "reviewing", "t1"],
      [false, [pass(1)], "running", null],
      [false, [], "reviewing", null],
      [true, [pass(1)], "reviewing", null],
    ];
    for (const [review, passes, state, tree] of cases) {
      const fold = await wave(review, passes);
      expect(passedReview(fold, fold.tasks[0]!, states({ a: state }))?.tree ?? null).toBe(tree);
      expect(startableKeys(fold, states({ a: state })).includes("b")).toBe(tree !== null);
    }
  });

  test("passedReview: merging or reviewing with the last review approved", async () => {
    const review = (verdict: "approved" | "rejected"): WaveEvent => ({ at: "t3", kind: "task_review", key: "a", taskId: "id-a", round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: null, agent: { tier: "small", model: "test/reviewer", thinking: null }, verdict, status: "ok", findings: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 0 });
    const wave = (started: boolean, verdicts: ("approved" | "rejected")[]) => {
      const events: WaveEvent[] = [{ at: "t1", kind: "tasks", tasks: [{ ...spec("a"), review: true }] }];
      if (started) events.push({ at: "t2", kind: "task", key: "a", taskId: "id-a", sessionId: "s-a" });
      return read([...events, ...verdicts.map(review)]);
    };
    const cases: [boolean, ("approved" | "rejected")[], State | null, boolean][] = [
      [true, ["approved"], "merging", true],
      [true, ["rejected", "approved"], "reviewing", true],
      [true, ["approved", "rejected"], "reviewing", false],
      [true, [], "reviewing", false],
      [true, ["approved"], "running", false],
      [true, ["approved"], "done", false],
      [false, [], null, false],
    ];
    for (const [started, verdicts, state, passes] of cases) {
      const fold = await wave(started, verdicts);
      const passed = passedReview(fold, fold.tasks[0]!, states({ a: state }));
      expect(passed === null ? null : "verdict" in passed && passed.verdict).toEqual(passes ? "approved" : null);
    }
  });

  test("startableKeys: unstarted tasks whose stack has passed its review", async () => {
    const approved = (key: string): WaveEvent => ({ at: "t3", kind: "task_review", key, taskId: `id-${key}`, round: 1, tree: "t", base: "b", change: "c", contracts: null, sessionId: null, agent: { tier: "small", model: "test/reviewer", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 0 });
    const started = (key: string): WaveEvent => ({ at: "t2", kind: "task", key, taskId: `id-${key}`, sessionId: `s-${key}` });
    const pair = (reviewed: boolean) => read([{ at: "t1", kind: "tasks", tasks: [{ ...spec("a"), review: true }, spec("b", ["a"])] }, started("a"), ...(reviewed ? [approved("a")] : [])]);
    const pairCases: [State, boolean, boolean][] = [
      ["done", false, true],
      ["merging", true, true],
      ["reviewing", true, true],
      ["reviewing", false, false],
      ["running", true, false],
      ["cancelled", true, false],
    ];
    for (const [state, reviewed, startable] of pairCases) {
      expect(startableKeys(await pair(reviewed), states({ a: state })).includes("b")).toBe(startable);
    }
    const chain = await read([{ at: "t1", kind: "tasks", tasks: [{ ...spec("a"), review: true }, { ...spec("b", ["a"]), review: true }, spec("c", ["b"])] }, started("a"), started("b"), approved("a"), approved("b")]);
    expect(startableKeys(chain, states({ a: "merging", b: "reviewing" }))).toEqual(["c"]);
    expect(startableKeys(chain, states({ a: "running", b: "reviewing" }))).toEqual([]);
  });

  test("strandedKeys: started live tasks whose stack holds a cancelled or missing task", async () => {
    const wave = await folded(
      [spec("x"), spec("y"), spec("a", ["x"]), spec("b", ["a"]), spec("c", ["nope"]), spec("p", ["x"]), spec("dn", ["x"]), spec("cn", ["x"]), spec("r", ["y"])],
      ["x", "y", "a", "b", "c", "dn", "cn", "r"],
    );
    expect(strandedKeys(wave, states({ x: "cancelled", y: "blocked", dn: "done", cn: "cancelled" }))).toEqual(["a", "b", "c"]);
  });

  test("a tasks event's dropped keys: pending tasks that count as cancelled from then on; started ones stay", async () => {
    const events: WaveEvent[] = [
      { at: "t1", kind: "tasks", tasks: [spec("a"), spec("b", ["a"]), spec("c", ["b"])] },
      { at: "t2", kind: "task", key: "a", taskId: "id-a", sessionId: "s-a" },
      { at: "t3", kind: "tasks", tasks: [spec("d", ["a"])], dropped: ["a", "b", "c", "nope"] },
    ];
    const f = await read(events);
    const done = states({ a: "cancelled" });
    expect(f.tasks.map((task) => [task.key, waveTaskState(task, done)])).toEqual([
      ["a", "cancelled"],
      ["b", "cancelled"],
      ["c", "cancelled"],
      ["d", "pending"],
    ]);
    expect([unreachableKeys(f, done), startableKeys(f, states({ a: "done" }))]).toEqual([["d"], ["d"]]);
    expect(f.tasks[0]?.dropped).toBeUndefined();
  });

  test("readyForReview: every task done or cancelled, at least one done", async () => {
    const all = await folded([spec("a"), spec("b"), spec("c", ["a"])], ["a", "b", "c"]);
    expect(readyForReview(all, states({ a: "done", b: "cancelled", c: "done" }))).toBe(true);
    expect(readyForReview(all, states({ a: "done", b: "blocked", c: "done" }))).toBe(false);
    expect(readyForReview(all, states({ a: "cancelled", b: "cancelled", c: "cancelled" }))).toBe(false);
    expect(readyForReview(await fold(), states({ a: "done", b: "done" }))).toBe(false);
    expect(readyForReview(await folded([]), states({}))).toBe(false);
  });

  test("allCancelled: tasks, all cancelled", async () => {
    const all = await folded([spec("a"), spec("b")], ["a", "b"]);
    expect(allCancelled(all, states({ a: "cancelled", b: "cancelled" }))).toBe(true);
    expect(allCancelled(all, states({ a: "cancelled", b: "done" }))).toBe(false);
    expect(allCancelled(await folded([spec("a"), spec("b")], ["a"]), states({ a: "cancelled" }))).toBe(false);
    expect(allCancelled(await folded([]), states({}))).toBe(false);
  });
});

test("validateTaskSpecs refuses each malformed spec, a repeated key, an unknown or own after, and a cycle", () => {
  const rows: [unknown, { key: string }[]][] = [
    [[], []],
    ["a", []],
    [[1], []],
    [[spec("a b")], []],
    [[spec("a"), spec("a")], []],
    [[spec("a")], [{ key: "a" }]],
    [[{ ...spec("a"), title: " " }], []],
    [[{ key: "a", title: "t" }], []],
    [[{ ...spec("a"), after: "b" }], []],
    [[{ ...spec("a"), model: "a/b" }], []],
    [[spec("a", ["x"])], [{ key: "b" }]],
    [[spec("a", ["a"])], []],
    [[spec("a", ["c"]), spec("b", ["a"]), spec("c", ["b"])], []],
  ];
  const code = ([raw, existing]: (typeof rows)[number]) => {
    try {
      validateTaskSpecs(raw, existing);
      return null;
    } catch (error) {
      return (error as FactoryError).code;
    }
  };
  expect(rows.map(code)).toEqual(rows.map(() => "invalid"));
});

test("validateTaskSpecs keeps a task role when given and refuses an unknown one", () => {
  const cases: { role?: string; expected: TaskRole | undefined | "invalid" }[] = [{ role: "documenter", expected: "documenter" }, { expected: undefined }, { role: "writer", expected: "invalid" }];
  for (const { role, expected } of cases) {
    const raw = [{ key: "a", title: "feat: Task a", request: "do a", ...(role === undefined ? {} : { role }) }];
    if (expected === "invalid") {
      expect(() => validateTaskSpecs(raw)).toThrow(expect.objectContaining({ code: "invalid" }));
      continue;
    }
    const [entry] = validateTaskSpecs(raw);
    expect(entry!.role).toBe(expected);
    expect("role" in entry!).toBe(expected !== undefined);
  }
});

test("validateTaskSpecs normalises a structured body and refuses change without tests", () => {
  const [entry] = validateTaskSpecs([{ key: "a", title: "feat: Task a", change: "do a", tests: [] }]);
  expect(entry).toMatchObject({ change: "do a", contracts: [], tests: [] });
  expect("request" in entry!).toBe(false);
  const refusal = (() => {
    try {
      validateTaskSpecs([{ key: "b", title: "feat: Task b", change: "do b" }]);
    } catch (error) {
      return (error as FactoryError).code;
    }
  })();
  expect(refusal).toBe("invalid");
});

test("checkFileOverlaps refuses overlapping files of unordered tasks of the wave", () => {
  type Task = { key: string; after?: string[]; files?: string[] };
  const rows: [Task[], boolean][] = [
    [[{ key: "a", files: ["src/x.ts"] }, { key: "b", files: ["src/x.ts"] }], true],
    [[{ key: "a", files: ["src/"] }, { key: "b", files: ["src/x.ts"] }], true],
    [[{ key: "a", files: ["src/x.ts"] }, { key: "b", files: ["src/xy.ts"] }], false],
    [[{ key: "a", files: ["src/"] }, { key: "m", after: ["a"] }, { key: "b", after: ["m"], files: ["src/x.ts"] }], false],
    [[{ key: "a", files: ["src/x.ts"] }, { key: "b" }], false],
  ];
  const refused = ([tasks]: (typeof rows)[number]) => {
    try {
      checkFileOverlaps(tasks);
      return false;
    } catch (error) {
      return (error as FactoryError).code === "refused";
    }
  };
  expect(rows.map(refused)).toEqual(rows.map(([, expected]) => expected));
});
