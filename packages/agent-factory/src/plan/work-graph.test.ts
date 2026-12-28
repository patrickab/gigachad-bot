/** The guarantees of the contracts work-graph and work-graph-answer that `work-graph.ts` keeps by itself: links, parents, states, causes, progress, actions. */
import { describe, expect, test } from "bun:test";
import type { BrainstormItem, Standstill, WaveReason, WorkCause, WorkNode } from "../answers.ts";
import { OUTPUT_LIMIT_REASON } from "../task/output-limits.ts";
import { ENGINE_REASON_PREFIX } from "../task/state.ts";
import type { UpstreamState } from "../wave-graph/goal-links.ts";
import type { WaveUpstream } from "../wave/wave-links.ts";
import { initialFold } from "../wave/wave-record.ts";
import { declaration } from "../wave/wave-test-kit.ts";
import type { PlanStanding } from "./plan-standing.ts";
import { workGraph, type WorkTaskInput, type WorkWaveInput } from "./work-graph.ts";

const RUNNING: PlanStanding = { state: "running", why: null, cause: null, waitsFor: [], after: [], isStarted: true };

const item = (fields: { id: string } & Record<string, unknown>): BrainstormItem => ({ seq: 1, at: "", by: "user", ...fields });
const plan = (id: string, stores: string[] = [], planName = id) => item({ id, plan_name: planName, factory_plans: stores });
const task = (key: string, state: WorkTaskInput["state"], after: string[] = []): WorkTaskInput => ({ key, id: `id-${key}`, title: key, after, state, interrupted: false, reason: null, failure: null });

function wave(id: string, fields: Partial<WorkWaveInput> = {}): WorkWaveInput {
  const stage = fields.stage ?? "building";
  const tasks = fields.tasks ?? [];
  const counts = { done: tasks.filter(({ state }) => state === "done").length, total: tasks.length };
  return { id, tag: `p/${id}`, title: "feat", plan: "app/p", specifications: [], stage, reason: null, detail: null, after: [], interrupted: false, stuck: false, counts, isStarted: stage !== "queued", isBuilt: stage === "reviewing" || stage === "merged", isProofRunning: false, tasks, ...fields };
}

type UpstreamFields = { planName?: string; reason?: string | null; stage?: WorkWaveInput["stage"] };
/** The upstream wave `id` of the plan `planName`; `id` null: the goal `goal-1` without a wave. */
function upstream(id: string | null, state: UpstreamState, { planName = "p", reason = null, stage = "building" }: UpstreamFields = {}): WaveUpstream {
  const wave = id === null ? null : { ...initialFold(declaration(id, { tag: `${planName}/${id}` })), stage };
  return { link: { id: "goal-1", reason }, wave, planName, state, isSameRepository: true, isSamePlan: planName === "p" };
}

/** The nodes of the plans `plans`, each running unless `standings` says otherwise. */
function nodesOf(input: { plans?: BrainstormItem[]; specifications?: BrainstormItem[]; standings?: Record<string, PlanStanding>; waves?: WorkWaveInput[]; upstreams?: Record<string, WaveUpstream[]> }): WorkNode[] {
  const { plans = [plan("plan-1", ["app/p"])], specifications = [], standings = {}, waves = [], upstreams = {} } = input;
  const logs = { plan: { seq: 1, items: plans }, specification: { seq: 1, items: specifications } };
  const allStandings = new Map(plans.map(({ id }) => [id, standings[id] ?? RUNNING]));
  return workGraph({ logs, standings: allStandings, waves, upstreams: new Map(Object.entries(upstreams)) }).nodes;
}
const nodeOf = (nodes: WorkNode[], id: string) => nodes.find((node) => node.id === id)!;

describe("waves", () => {
  test("one claimed by two plan records appears once, under the first; one of no plan record is left out", () => {
    const plans = [plan("plan-1", ["app/p"]), plan("plan-2", ["app/p"])];
    const nodes = nodesOf({ plans, waves: [wave("w1", { tasks: [task("a", "running")] }), wave("w2", { plan: "app/other" })] });
    expect(nodes.map(({ id, parent }) => [id, parent])).toEqual([["plan-1", null], ["plan-2", null], ["w1", "plan-1"], ["id-a", "w1"]]);
  });

  test.each([
    ["open", "building", false, "waiting"],
    ["built", "reviewing", true, "waiting"],
    ["merged", "merged", true, "waiting"],
    ["open", "blocked", false, "stuck"],
    ["cancelled", "cancelled", false, "stuck"],
  ] as const)("a queued wave after a %s one in stage %s: fulfilled %p, %s", (upstreamState, stage, isFulfilled, state) => {
    const waves = [wave("w1", { stage }), wave("w2", { stage: "queued" })];
    const second = nodeOf(nodesOf({ waves, upstreams: { w2: [upstream("w1", upstreamState, { stage })] } }), "w2");
    expect(second.after).toEqual([{ id: "w1", reason: null, fulfilled: isFulfilled }]);
    expect(second.state).toBe(state);
    expect(second.why?.includes("p/w1") ?? false).toBe(!isFulfilled);
  });

  const afterOtherPlan = (fields: Partial<WorkWaveInput>, state: UpstreamState, stage: WorkWaveInput["stage"] = "building") =>
    nodeOf(nodesOf({ waves: [wave("w2", fields)], upstreams: { w2: [upstream("w9", state, { planName: "q", reason: "it reads the records", stage })] } }), "w2");

  test("a wave of another plan is a link with its reason, named in why while it holds the wave back", () => {
    const held = afterOtherPlan({ stage: "queued" }, "open");
    expect(held).toMatchObject({ after: [{ id: "w9", reason: "it reads the records", fulfilled: false }], state: "waiting", why: expect.stringContaining("q/w9 of plan q") });
    expect(afterOtherPlan({ stage: "queued" }, "cancelled", "cancelled").state).toBe("stuck");
    expect(afterOtherPlan({ stage: "queued" }, "open", "blocked").state).toBe("stuck");
    expect(afterOtherPlan({ stage: "queued" }, "merged", "merged").why).toBeNull();
  });

  test("a started wave's link is fulfilled once its merge may go on: until then it runs, and waits once its tasks are done", () => {
    const linkAndState = (node: WorkNode) => [node.after[0]!.fulfilled, node.state];
    const allDone = { isBuilt: true, tasks: [task("a", "done"), task("b", "cancelled")] };
    const atWork = { isBuilt: true, tasks: [task("a", "done"), task("b", "running")] };
    expect(linkAndState(afterOtherPlan({ stage: "queued" }, "built"))).toEqual([true, "waiting"]);
    expect(linkAndState(afterOtherPlan(atWork, "built"))).toEqual([false, "running"]);
    expect(linkAndState(afterOtherPlan(allDone, "merged", "merged"))).toEqual([true, "running"]);
    const held = afterOtherPlan(allDone, "built");
    expect([...linkAndState(held), held.why]).toEqual([false, "waiting", expect.stringContaining("q/w9 of plan q")]);
    expect(linkAndState(afterOtherPlan(allDone, "cancelled", "cancelled"))).toEqual([false, "stuck"]);
  });

  test("a wave behind a node of another plan that is stuck is stuck", () => {
    const plans = [plan("plan-1", ["app/p"]), plan("plan-2", ["app/q"])];
    const waves = [wave("w1", { interrupted: true }), wave("w2", { plan: "app/q", stage: "queued" })];
    expect(nodeOf(nodesOf({ plans, waves, upstreams: { w2: [upstream("w1", "open")] } }), "w2").state).toBe("stuck");
  });

  test.each([
    ["no_wave", "waiting"],
    ["deleted", "stuck"],
  ] as const)("an upstream without a wave (%s) is no link, only named in why: %s", (upstreamState, state) => {
    const node = nodeOf(nodesOf({ waves: [wave("w2", { stage: "queued" })], upstreams: { w2: [upstream(null, upstreamState)] } }), "w2");
    expect(node).toMatchObject({ after: [], state, why: expect.stringContaining("goal-1") });
  });

  test("a final wave lists its links as fulfilled: its goals' to the newest wave not cancelled of each, once per wave", () => {
    const goal = (id: string, planName: string, after: string[] = []) => item({ id, plan_name: planName, after });
    const plans = [plan("plan-1", ["app/p"]), plan("plan-2", ["app/q"])];
    const specifications = [goal("s1", "plan-1", ["s2", "s3: it draws them", "s4: the same wave", "s5"]), goal("s2", "plan-1"), goal("s3", "plan-2"), goal("s4", "plan-2"), goal("s5", "plan-2")];
    const waves = [
      wave("current", { plan: "app/q", specifications: ["s3", "s4"] }),
      wave("cancelled", { plan: "app/q", specifications: ["s3", "s4"], stage: "cancelled" }),
      wave("merged", { stage: "merged", specifications: ["s1", "s2"], after: ["stored-by-an-earlier-release"] }),
      wave("fix", { stage: "merged", after: ["merged"] }),
    ];
    const nodes = nodesOf({ plans, specifications, waves });
    expect(nodeOf(nodes, "merged").after).toEqual([{ id: "current", reason: "it draws them", fulfilled: true }]);
    expect(nodeOf(nodes, "fix").after).toEqual([{ id: "merged", reason: null, fulfilled: true }]);
  });

  test.each([
    [{ stage: "blocked", reason: "gates", detail: "bun test failed" }, "bun test failed"],
    [{ stage: "building", interrupted: true }, "retry"],
  ] as const)("reads stuck with its reason: %j", (fields, why) => {
    expect(nodeOf(nodesOf({ waves: [wave("w1", fields)] }), "w1")).toMatchObject({ state: "stuck", why: expect.stringContaining(why) });
  });

  test("one that stands still is stuck with the standstill's reason, and runs while its orchestrator is still to be told", () => {
    const standstill: Standstill = { cause: "task_stopped", tasks: ["a"], since: "2026-01-01T00:00:00.000Z", reason: "task a was stopped", next: "tasks.retry", waiting: [] };
    const standing = (stuck: boolean) => nodeOf(nodesOf({ waves: [wave("w1", { standstill, stuck })] }), "w1");
    expect(standing(true)).toMatchObject({ state: "stuck", why: standstill.reason });
    expect(standing(false)).toMatchObject({ state: "running", why: null });
  });
});

describe("causes", () => {
  const causeOf = ({ cause, waitsFor }: WorkNode) => ({ cause, waitsFor });
  const waveNode = (fields: Partial<WorkWaveInput>, upstreams: WaveUpstream[] = [], others: WorkWaveInput[] = []) =>
    nodeOf(nodesOf({ waves: [...others, wave("w", fields)], upstreams: { w: upstreams } }), "w");
  const taskNode = (fields: Partial<WorkTaskInput>, waveFields: Partial<WorkWaveInput> = {}) =>
    nodeOf(nodesOf({ waves: [wave("w", { tasks: [{ ...task("a", "running"), ...fields }], ...waveFields })] }), "id-a");

  test.each([
    ["conflict", "conflict"],
    ["gates", "gates_failed"],
    ["dirty", "dirty_checkout"],
    ["infra", "infrastructure"],
    ["review_failed", "review_failed"],
    ["rejected", "rejected"],
    [null, "other"],
  ] as [WaveReason | null, WorkCause][])("a wave blocked for %p: %s", (reason, cause) => {
    expect(causeOf(waveNode({ stage: "blocked", reason, tasks: [task("a", "blocked")] }))).toEqual({ cause, waitsFor: [] });
  });

  test.each([
    ["conflict: its 2 conflict rounds are used up", "conflict"],
    ["dirty", "dirty_checkout"],
    ["infra: no space left", "infrastructure"],
    [`${ENGINE_REASON_PREFIX}connection refused`, "infrastructure"],
    ["pipeline_error: boom", "infrastructure"],
    ["agent_error", "infrastructure"],
    ["agent_error: no such role", "infrastructure"],
    ["rebase_failed: bad object", "infrastructure"],
    ["review_malformed", "review_failed"],
    ["review_failed: no verdict", "review_failed"],
    ["max_rounds: gates", "rounds_used_up"],
    [OUTPUT_LIMIT_REASON, "output_limit"],
    ["stopped", "stopped"],
    ["merge_failed", "merge_failed"],
    ["main_checkout_changed: the worktree has no change", "main_checkout_changed"],
    ["interrupted", "runner_ended"],
    ["a reason of an older release", "other"],
    [null, "other"],
  ] as [string | null, WorkCause][])("a task blocked for %p: %s", (reason, cause) => {
    expect(causeOf(taskNode({ state: "blocked", reason }))).toEqual({ cause, waitsFor: [] });
  });

  test.each([
    [{ interrupted: true }, "runner_ended"],
    [{ isProofRunning: true }, "gate_proof"],
    [{ waitingForSlot: "cores" }, "cores"],
    [{ waitingForSlot: "pi-slot" }, "work_folder"],
    [{ stage: "queued" }, "start_pending"],
  ] as [Partial<WorkWaveInput>, WorkCause][])("a wave with %j: %s", (fields, cause) => {
    expect(causeOf(waveNode(fields))).toEqual({ cause, waitsFor: [] });
  });

  test.each([
    [{ interrupted: true }, "runner_ended"],
    [{ waitingForSlot: "cores" }, "cores"],
    [{ waitingForSlot: "pi-slot" }, "work_folder"],
    [{ state: "pending" }, "start_pending"],
  ] as [Partial<WorkTaskInput>, WorkCause][])("a task with %j: %s", (fields, cause) => {
    expect(causeOf(taskNode(fields))).toEqual({ cause, waitsFor: [] });
  });

  test("a wave that stands still names the tasks that hold it", () => {
    const standstill: Standstill = { cause: "tasks_unreachable", tasks: ["b", "c"], since: "", reason: "b and c can never start", next: "", waiting: [] };
    const tasks = [task("a", "done"), task("b", "pending", ["gone"]), task("c", "pending", ["b"])];
    expect(causeOf(waveNode({ standstill, stuck: true, tasks }))).toEqual({ cause: "child_stuck", waitsFor: ["id-b", "id-c"] });
  });

  const running = wave("running");
  const blocked = wave("blocked", { stage: "blocked" });
  const cancelled = wave("cancelled", { stage: "cancelled" });
  const onRunning = upstream("running", "open");
  const onBlocked = upstream("blocked", "open", { stage: "blocked" });
  const onCancelled = upstream("cancelled", "cancelled", { stage: "cancelled" });

  test.each([
    ["at work", [onRunning], "dependency", ["running"]],
    ["at work and stuck", [onRunning, onBlocked], "dependency_stuck", ["running", "blocked"]],
    ["at work, stuck and lost", [onRunning, onBlocked, onCancelled], "dependency_lost", ["running", "blocked", "cancelled"]],
    ["at work, needed by two of its goals", [onRunning, onRunning], "dependency", ["running"]],
    ["deleted, beside one at work", [onRunning, upstream(null, "deleted")], "dependency_lost", ["running"]],
    ["without a wave", [upstream(null, "no_wave")], "dependency", []],
    ["no node, at work", [upstream("w9", "open")], "dependency", []],
    ["no node, blocked", [upstream("w9", "open", { stage: "blocked" })], "dependency_stuck", []],
    ["no node, cancelled", [upstream("w9", "cancelled", { stage: "cancelled" })], "dependency_lost", []],
  ] as const)("a queued wave behind upstreams %s", (_, upstreams, cause, waitsFor) => {
    const node = waveNode({ stage: "queued" }, [...upstreams], [running, blocked, cancelled]);
    expect(causeOf(node)).toEqual({ cause, waitsFor: [...waitsFor] });
    for (const { wave: awaited, link } of upstreams) expect(node.why).toContain(awaited?.tag ?? link.id);
  });

  test("a built wave waits for the upstream that holds back its merge", () => {
    expect(causeOf(waveNode({ isBuilt: true, tasks: [task("a", "done")] }, [upstream("running", "built")], [running]))).toEqual({ cause: "dependency", waitsFor: ["running"] });
  });

  test.each([
    [["running"], "dependency", ["id-running"]],
    [["done", "running", "blocked"], "dependency_stuck", ["id-running", "id-blocked"]],
    [["running", "blocked", "cancelled"], "dependency_lost", ["id-running", "id-blocked", "id-cancelled"]],
    [["blocked", "gone"], "dependency_lost", ["id-blocked"]],
  ] as const)("a pending task after %j: %s", (after, cause, waitsFor) => {
    const siblings = (["done", "running", "blocked", "cancelled"] as const).map((state) => task(state, state));
    const nodes = nodesOf({ waves: [wave("w", { tasks: [...siblings, task("a", "pending", [...after])] })] });
    expect(causeOf(nodeOf(nodes, "id-a"))).toEqual({ cause, waitsFor: [...waitsFor] });
  });

  test("a plan has its standing's cause, and the awaited waves that are nodes", () => {
    const standing: PlanStanding = { ...RUNNING, state: "waiting", why: "it waits for waves", cause: "dependency", waitsFor: ["running", "elsewhere"] };
    expect(causeOf(nodeOf(nodesOf({ waves: [running], standings: { "plan-1": standing } }), "plan-1"))).toEqual({ cause: "dependency", waitsFor: ["running"] });
  });

  test("no node that runs or is over has a cause", () => {
    const over = [wave("merged", { stage: "merged", tasks: [task("done", "done")] }), wave("dropped", { stage: "cancelled", tasks: [task("never", "pending")] })];
    const nodes = nodesOf({ waves: [...over, wave("w", { tasks: [task("a", "running"), task("b", "cancelled"), task("c", "reviewing")] })], upstreams: { w: [onRunning] } });
    expect(new Set(nodes.map(({ state }) => state))).toEqual(new Set(["running", "done", "cancelled"]));
    for (const node of nodes) expect(causeOf(node)).toEqual({ cause: null, waitsFor: [] });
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

test("a plan has one link per plan its standing waits for, and that standing's why", () => {
  const after = [{ id: "plan-2", reason: "it reads the records", fulfilled: false }, { id: "plan-3", reason: null, fulfilled: true }];
  const standing: PlanStanding = { state: "waiting", why: "it waits for wave q/w9 of plan q", cause: "dependency", waitsFor: ["w9"], after, isStarted: true };
  const nodes = nodesOf({ plans: [plan("plan-1"), plan("plan-2"), plan("plan-3")], standings: { "plan-1": standing } });
  expect(nodeOf(nodes, "plan-1")).toMatchObject({ after, state: "waiting", why: standing.why, actions: [] });
});

test.each([
  ["draft", false, ["approve", "park"]],
  ["parked", false, ["unpark"]],
  ["waiting", false, ["withdraw"]],
  ["stuck", false, ["withdraw"]],
  ["stuck", true, []],
  ["running", true, []],
] as const)("the actions of a %s plan, started %p", (state, isStarted, actions) => {
  const standings = { "plan-1": { ...RUNNING, state, isStarted } };
  expect(nodeOf(nodesOf({ standings }), "plan-1").actions).toEqual([...actions]);
});
