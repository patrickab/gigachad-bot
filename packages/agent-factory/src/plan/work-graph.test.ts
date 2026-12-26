/** The guarantees of contract work-graph that `work-graph.ts` keeps by itself: links, parents, states, progress, actions. */
import { describe, expect, test } from "bun:test";
import type { BrainstormItem, WorkNode } from "../answers.ts";
import type { PlanStanding } from "./plan-standing.ts";
import { workGraph, type WorkGraphInput, type WorkTaskInput, type WorkWaveInput } from "./work-graph.ts";

const RUNNING: PlanStanding = { state: "running", why: null, after: [], isStarted: true };

const item = (fields: { id: string } & Record<string, unknown>): BrainstormItem => ({ seq: 1, at: "", by: "user", ...fields });
const plan = (id: string, stores: string[] = [], planName = id) => item({ id, plan_name: planName, factory_plans: stores });
const task = (key: string, state: WorkTaskInput["state"], after: string[] = []): WorkTaskInput => ({ key, id: `id-${key}`, title: key, after, state, interrupted: false, failure: null });

function wave(id: string, fields: Partial<WorkWaveInput> = {}): WorkWaveInput {
  const stage = fields.stage ?? "building";
  const tasks = fields.tasks ?? [];
  const counts = { done: tasks.filter(({ state }) => state === "done").length, total: tasks.length };
  return { id, tag: `p/${id}`, title: "feat", plan: "app/p", specifications: [], stage, reason: null, detail: null, after: [], interrupted: false, stuck: false, counts, isStarted: stage !== "queued", isBuilt: stage === "reviewing" || stage === "merged", isProofRunning: false, tasks, ...fields };
}

/** The nodes of the plans `plans`, each running unless `standings` says otherwise. */
function nodesOf(input: { plans?: BrainstormItem[]; specifications?: BrainstormItem[]; standings?: Record<string, PlanStanding>; waves?: WorkWaveInput[]; otherWaves?: WorkGraphInput["otherWaves"] }): WorkNode[] {
  const { plans = [plan("plan-1", ["app/p"])], specifications = [], standings = {}, waves = [], otherWaves = new Map() } = input;
  const logs = { plan: { seq: 1, items: plans }, specification: { seq: 1, items: specifications } };
  const allStandings = new Map(plans.map(({ id }) => [id, standings[id] ?? RUNNING]));
  return workGraph({ logs, standings: allStandings, waves, otherWaves }).nodes;
}
const nodeOf = (nodes: WorkNode[], id: string) => nodes.find((node) => node.id === id)!;

describe("waves", () => {
  test("one claimed by two plan records appears once, under the first; one of no plan record is left out", () => {
    const plans = [plan("plan-1", ["app/p"]), plan("plan-2", ["app/p"])];
    const nodes = nodesOf({ plans, waves: [wave("w1", { tasks: [task("a", "running")] }), wave("w2", { plan: "app/other" })] });
    expect(nodes.map(({ id, parent }) => [id, parent])).toEqual([["plan-1", null], ["plan-2", null], ["w1", "plan-1"], ["id-a", "w1"]]);
  });

  test.each([
    ["building", false, "waiting"],
    ["reviewing", true, "waiting"],
    ["merged", true, "waiting"],
    ["blocked", false, "stuck"],
    ["cancelled", false, "stuck"],
  ] as const)("a queued wave after a %s one: fulfilled %p, %s", (stage, isFulfilled, state) => {
    const second = nodeOf(nodesOf({ waves: [wave("w1", { stage }), wave("w2", { stage: "queued", after: ["w1"] })] }), "w2");
    expect(second.after).toEqual([{ id: "w1", reason: null, fulfilled: isFulfilled }]);
    expect(second.state).toBe(state);
    expect(second.why?.includes("p/w1") ?? false).toBe(!isFulfilled);
  });

  test("a started wave's link stays fulfilled once the wave it is stacked on is blocked", () => {
    const second = nodeOf(nodesOf({ waves: [wave("w1", { stage: "blocked" }), wave("w2", { after: ["w1"] })] }), "w2");
    expect([second.after[0]!.fulfilled, second.state]).toEqual([true, "running"]);
  });

  test("a dependency of another plan is no link, only named in why while it holds the wave back", () => {
    const waitingFor = (other: Parameters<typeof wave>[1]) => {
      const otherWaves = new Map([["other-wave", wave("w9", other)]]);
      return nodeOf(nodesOf({ waves: [wave("w2", { stage: "queued", after: ["other-wave"] })], otherWaves }), "w2");
    };
    const held = waitingFor({ stage: "building" });
    expect([held.after, held.state, held.why]).toEqual([[], "waiting", expect.stringContaining("p/w9")]);
    expect(waitingFor({ stage: "cancelled" }).state).toBe("stuck");
    expect(waitingFor({ stage: "merged" }).why).toBeNull();
    const removed = nodeOf(nodesOf({ waves: [wave("w2", { stage: "queued", after: ["abcdef12-gone"], stuck: true })] }), "w2");
    expect([removed.after, removed.state, removed.why]).toEqual([[], "stuck", expect.stringContaining("abcdef12")]);
  });

  test.each([
    [{ stage: "blocked", reason: "gates", detail: "bun test failed" }, "bun test failed"],
    [{ stage: "building", interrupted: true }, "retry"],
    [{ stage: "building", stuck: true }, "never start"],
  ] as const)("reads stuck with its reason: %j", (fields, why) => {
    expect(nodeOf(nodesOf({ waves: [wave("w1", fields)] }), "w1")).toMatchObject({ state: "stuck", why: expect.stringContaining(why) });
  });
});

describe("waiting work", () => {
  const coder = (key: string, state: WorkTaskInput["state"], fields: Partial<WorkTaskInput> = {}) => ({ ...task(key, state), ...fields });
  const onCores = coder("a", "running", { waitingForSlot: "cores" });

  test.each([
    ["its base's proof runs", { isProofRunning: true }, "waiting", "proof"],
    ["its base's proof failed", { stage: "blocked", reason: "gates" }, "stuck", undefined],
    ["it waits for cores", { waitingForSlot: "cores" }, "waiting", "cores"],
    ["it waits for a pi-slot, its task under review", { waitingForSlot: "pi-slot", tasks: [coder("a", "reviewing")] }, "waiting", "pi-slot"],
    ["it waits for cores as its task does", { waitingForSlot: "cores", tasks: [onCores] }, "waiting", "cores"],
    ["a task is at work beside the wait", { waitingForSlot: "cores", tasks: [onCores, coder("b", "running")] }, "running", undefined],
  ] as const)("a wave, when %s: %j", (_, fields, state, awaited) => {
    const node = nodeOf(nodesOf({ waves: [wave("w1", fields as Partial<WorkWaveInput>)] }), "w1");
    expect([node.state, node.waitingFor]).toEqual([state, awaited]);
  });

  test("a task waits for its slot, one waiting for a dependency names none", () => {
    const tasks = [coder("a", "running", { waitingForSlot: "pi-slot" }), task("b", "pending", ["a"])];
    const nodes = nodesOf({ waves: [wave("w1", { tasks })] });
    expect(["id-a", "id-b"].map((id) => [nodeOf(nodes, id).state, nodeOf(nodes, id).waitingFor])).toEqual([["waiting", "pi-slot"], ["waiting", undefined]]);
  });
});

describe("tasks", () => {
  test("link by task id, fulfilled once merged; one behind a cancelled or blocked task is stuck, through others too", () => {
    const tasks = [task("a", "done"), task("b", "running", ["a", "a"]), task("c", "pending", ["a", "b"]), task("d", "blocked"), task("e", "pending", ["d"]), task("f", "pending", ["e"]), task("g", "pending", ["nowhere"])];
    const nodes = nodesOf({ waves: [wave("w1", { tasks })] }).filter(({ kind }) => kind === "task");
    const linksOf = (node: WorkNode) => node.after.map(({ id, fulfilled }) => [id, fulfilled]);
    expect(nodes.map((node) => [node.id, node.state, linksOf(node)])).toEqual([
      ["id-a", "done", []],
      ["id-b", "running", [["id-a", true]]],
      ["id-c", "waiting", [["id-a", true], ["id-b", false]]],
      ["id-d", "stuck", []],
      ["id-e", "stuck", [["id-d", false]]],
      ["id-f", "stuck", [["id-e", false]]],
      ["id-g", "stuck", []],
    ]);
    expect(nodeOf(nodes, "id-g").why).toContain("nowhere");
  });

  test("one never started in a cancelled wave is cancelled", () => {
    expect(nodeOf(nodesOf({ waves: [wave("w1", { stage: "cancelled", tasks: [task("a", "pending")] })] }), "id-a").state).toBe("cancelled");
  });
});

describe("progress", () => {
  const specifications = ["s1", "s2"].map((id) => item({ id, plan_name: "plan-1" }));

  test("a plan counts its specifications with a merged wave, a wave its merged tasks; null without parts", () => {
    const waves = [
      wave("w1", { stage: "merged", specifications: ["s1", "removed"], tasks: [task("a", "done")] }),
      wave("w2", { specifications: ["s2"], tasks: [task("b", "done"), task("c", "running")] }),
      wave("w3"),
    ];
    const nodes = nodesOf({ specifications, waves });
    expect(["plan-1", "w1", "w2", "w3", "id-a"].map((id) => nodeOf(nodes, id).progress)).toEqual([{ done: 1, total: 2 }, { done: 1, total: 1 }, { done: 1, total: 2 }, null, null]);
    expect(nodeOf(nodesOf({}), "plan-1").progress).toBeNull();
  });

  test("a landed plan has done all, also with a specification written since", () => {
    const standings = { "plan-1": { ...RUNNING, state: "done" as const } };
    expect(nodeOf(nodesOf({ specifications, standings }), "plan-1").progress).toEqual({ done: 2, total: 2 });
  });
});

test.each([
  ["draft", false, ["approve", "edit_links", "park"]],
  ["parked", false, ["unpark"]],
  ["waiting", false, ["withdraw", "edit_links"]],
  ["stuck", false, ["withdraw", "edit_links"]],
  ["stuck", true, []],
  ["running", true, []],
] as const)("the actions of a %s plan, started %p", (state, isStarted, actions) => {
  const standings = { "plan-1": { state, why: null, after: [], isStarted } };
  expect(nodeOf(nodesOf({ standings }), "plan-1").actions).toEqual([...actions]);
});
