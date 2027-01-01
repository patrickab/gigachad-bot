/** The split of a brainstorm answer (`brainstorm-settled.ts`) into its slim answer and the parts of ended plans. */
import { expect, test } from "bun:test";
import { BRAINSTORM_RECORDS, type BrainstormAnswer, type BrainstormItem, type BrainstormSlimAnswer, type GraphNode, type WorkNode } from "../answers.ts";
import { planDetails, slimAnswer } from "./brainstorm-settled.ts";

const item = (id: string, from: string[], fields: object = {}): BrainstormItem => ({ id, seq: 1, at: "2025-01-02T09:00:00.000Z", by: "user", from, ...fields });
const workNode = (kind: WorkNode["kind"], id: string, parent: string | null, state: WorkNode["state"], after: string[] = []): WorkNode =>
  ({ kind, id, parent, state, title: id, why: null, progress: null, after: after.map((upstream) => ({ id: upstream, reason: null, fulfilled: true })), actions: [] });
const graphNode = (kind: GraphNode["kind"], id: string, from: string[], fields: Partial<GraphNode> = {}): GraphNode =>
  ({ kind, id, from, title: id, state: null, status: "landed", cost: null, tokens: null, missing: [], needsOwner: false, ...fields });

const TOKENS = { input: 1, output: 2, cacheWrite: 3, cacheRead: 4 };
const agentNode = (id: string, from: string[], handle = id): GraphNode =>
  graphNode("agent", id, from, { cost: 1, tokens: TOKENS, span: { start: "2025-01-02T10:01:00.000Z", end: "2025-01-02T10:05:00.000Z" }, agent: { role: "coder", tier: null, model: null, thinking: null, cacheShare: null, handle, sessionIds: [] } });

/**
 * The plans `old` and `older` ended, `new` runs and `empty` was cancelled before it had a wave.
 * - The wave of `new` waits for `older-wave`
 * - `shared` served both ended plans, `old-reviewer` two of `old`'s nodes, each as a node of its own
 */
function wholeAnswer(): BrainstormAnswer {
  const texts = { today: ["a"], requirements: ["b"], constraints: ["c"] };
  const point = (plan: string) => item(`point-${plan}`, [plan], { state: "open", text: "t" });
  const logs = {
    idea: [item("idea-1", [], { title: "i", text: "long idea" })],
    question: [item("question-1", ["idea-1"], { title: "q", text: "shown at once" })],
    decision: [item("decision-1", ["question-1"], { title: "d", text: "long decision" })],
    plan: ["old", "older", "new", "empty"].map((id) => item(id, ["decision-1"], { plan_name: id })),
    specification: [
      item("specification-1", [], { title: "s", ...texts }),
      item("specification-old", [], { title: "s", plan_name: "old", ...texts }),
      item("specification-new", [], { title: "s", plan_name: "new", ...texts }),
    ],
    point: [point("new"), point("old"), item("point-closed", ["old", "older"], { state: "closed" })],
    feedback: [item("feedback-old", ["old"], { what: "w" })],
  };
  const graphRecords = BRAINSTORM_RECORDS.flatMap((name) => logs[name].map(({ id, from }) => graphNode(name, id, from as string[])));
  const span = { start: "2025-01-02T10:00:00.000Z", end: "2025-01-02T10:30:00.000Z" };
  return {
    version: 1, repo: "/r", store: "r/brainstorm",
    logs: Object.fromEntries(BRAINSTORM_RECORDS.map((name) => [name, { seq: 9, items: logs[name] }])) as BrainstormAnswer["logs"],
    graph: {
      roots: ["idea-1", "specification-1"],
      nodes: [
        ...graphRecords,
        ...["old", "older", "new"].flatMap((plan) => [graphNode("wave", `${plan}-wave`, [plan], { span }), graphNode("task", `${plan}-task`, [`${plan}-wave`], { state: "done" })]),
        graphNode("task", "old-dropped", ["old-wave"], { state: "cancelled" }),
        agentNode("old-reviewer", ["old-wave"]), agentNode("old-reviewer-again", ["old-task"], "old-reviewer"),
        agentNode("shared", ["old-wave", "older-wave"]), agentNode("new-coder", ["new-task"]), agentNode("empty-architect", ["empty"]),
      ],
    },
    work: {
      nodes: [
        workNode("plan", "old", null, "done"), workNode("plan", "older", null, "done"), workNode("plan", "new", null, "running"), workNode("plan", "empty", null, "cancelled"),
        workNode("wave", "old-wave", "old", "done"), workNode("wave", "older-wave", "older", "done"), workNode("wave", "new-wave", "new", "running", ["older-wave"]),
        workNode("task", "old-task", "old-wave", "done"), workNode("task", "old-dropped", "old-wave", "cancelled", ["old-task"]), workNode("task", "older-task", "older-wave", "done"), workNode("task", "new-task", "new-wave", "running"),
      ],
    },
  };
}

const ENDED_PLANS = ["old", "older", "empty"];
const foldedAnswer = (whole: BrainstormAnswer) => slimAnswer(whole, { foldSpecificationTexts: true });
const byId = <T extends { id: string }>(entries: readonly T[]) => Object.fromEntries(entries.map((entry) => [entry.id, entry]));
const ids = (entries: readonly { id: string }[]) => entries.map(({ id }) => id).sort();

/** What an answer holds, without the order of its lists. */
const contentsOf = ({ logs, graph, work, ...rest }: BrainstormAnswer) => ({
  ...rest, roots: graph.roots, graph: byId(graph.nodes), work: byId(work.nodes),
  logs: BRAINSTORM_RECORDS.map((name) => ({ name, seq: logs[name].seq, items: byId(logs[name].items) })),
});

test("the slim answer and every plan part together are the whole answer", () => {
  const whole = wholeAnswer();
  const { settledPlans, ...slim } = foldedAnswer(whole);
  const parts = Object.values(planDetails(whole, Object.keys(settledPlans))).map(({ part }) => part);
  const logs = structuredClone(slim.logs);
  logs.point.items.push(...parts.flatMap((part) => part.points));
  logs.feedback.items.push(...parts.flatMap((part) => part.feedback));
  const specificationById = byId(parts.flatMap((part) => part.specifications ?? []));
  logs.specification.items = logs.specification.items.map((slimItem) => specificationById[slimItem.id] ?? slimItem);
  const graph = { ...slim.graph, nodes: [...slim.graph.nodes, ...parts.flatMap((part) => part.graphNodes)] };
  const work = { nodes: [...slim.work.nodes, ...parts.flatMap((part) => part.workNodes)] };

  expect(Object.keys(settledPlans).sort()).toEqual([...ENDED_PLANS].sort());
  expect(contentsOf({ ...slim, logs, graph, work })).toEqual(contentsOf(whole));
  // Joined by id above: apart from the awaited wave no node comes twice.
  expect(graph.nodes).toHaveLength(whole.graph.nodes.length);
  expect(work.nodes).toHaveLength(whole.work.nodes.length + 1);
});

test("the slim answer lacks what hangs under ended plans and keeps the other records' texts", () => {
  const whole = wholeAnswer();
  const { logs, graph } = slimAnswer(whole);
  for (const name of ["idea", "question", "decision", "plan"] as const) expect(logs[name]).toEqual(whole.logs[name]);
  expect([ids(logs.point.items), ids(logs.feedback.items)]).toEqual([["point-new"], []]);
  expect(ids(graph.nodes.filter(({ kind }) => ["wave", "task", "agent"].includes(kind)))).toEqual(["new-coder", "new-task", "new-wave"]);
});

test("a specification lacks its texts in the slim answer once its plan ended, and is whole in the plan's part", () => {
  const whole = wholeAnswer();
  const [unplanned, ofEnded, ofLive] = whole.logs.specification.items;
  const { today, requirements, constraints, ...ofEndedWithoutTexts } = ofEnded!;
  expect(foldedAnswer(whole).logs.specification.items).toEqual([unplanned!, ofEndedWithoutTexts as BrainstormItem, ofLive!]);
  const parts = planDetails(whole, ENDED_PLANS);
  expect([parts.old, parts.older, parts.empty].map((plan) => plan!.part.specifications)).toEqual([[ofEnded!], [], []]);
});

test("a specification whose plan name a live plan shares keeps its texts", () => {
  const whole = wholeAnswer();
  whole.logs.plan.items.find(({ id }) => id === "new")!.plan_name = "old";
  expect(foldedAnswer(whole).logs.specification).toEqual(whole.logs.specification);
  expect(planDetails(whole, ["old"]).old!.part.specifications).toEqual([]);
});

test("a settled wave that a live node waits for stays in work alone, and its plan's part holds it too", () => {
  const whole = wholeAnswer();
  const { work, graph } = slimAnswer(whole);
  expect(ids(work.nodes)).toEqual(["empty", "new", "new-task", "new-wave", "old", "older", "older-wave"]);
  expect(ids(graph.nodes)).not.toContain("older-wave");
  expect(ids(planDetails(whole, ["older"]).older!.part.workNodes)).toEqual(["older-task", "older-wave"]);
});

test("a wave of an ended plan that a node outside it names only in `waitsFor` stays in work", () => {
  const whole = wholeAnswer();
  whole.work.nodes.find(({ id }) => id === "new")!.waitsFor = ["old-wave"];
  expect(ids(slimAnswer(whole).work.nodes)).toEqual(["empty", "new", "new-task", "new-wave", "old", "old-wave", "older", "older-wave"]);
});

test("what names several ended plans belongs to the first it names", () => {
  const { old, older } = planDetails(wholeAnswer(), ENDED_PLANS);
  expect(ids(old!.part.points)).toEqual(["point-closed", "point-old"]);
  expect(ids(old!.part.graphNodes)).toContain("shared");
  expect(ids(older!.part.graphNodes)).toEqual(["older-task", "older-wave"]);
});

/** As the log does it: an edit stamps the record with a new `seq`. */
const editRecord = (items: BrainstormItem[], id: string) => Object.assign(items.find((entry) => entry.id === id)!, { seq: 2 });
const removeRecord = (items: BrainstormItem[], id: string) => items.splice(items.findIndex((entry) => entry.id === id), 1);

test.each<[string, (answer: BrainstormAnswer) => void]>([
  ["an edited specification", ({ logs }) => editRecord(logs.specification.items, "specification-old")],
  ["a removed specification", ({ logs }) => removeRecord(logs.specification.items, "specification-old")],
  ["an edited point", ({ logs }) => editRecord(logs.point.items, "point-old")],
  ["a removed point", ({ logs }) => removeRecord(logs.point.items, "point-old")],
  ["an edited feedback record", ({ logs }) => editRecord(logs.feedback.items, "feedback-old")],
  ["a removed feedback record", ({ logs }) => removeRecord(logs.feedback.items, "feedback-old")],
  ["a changed graph node", ({ graph }) => Object.assign(graph.nodes.find(({ id }) => id === "old-task")!, { title: "renamed" })],
])("%s changes its plan's key only, alike in the slim answer and the details", (_, change) => {
  const keysOf = ({ settledPlans }: BrainstormSlimAnswer) => Object.fromEntries(Object.entries(settledPlans).map(([id, { key }]) => [id, key]));
  const before = keysOf(foldedAnswer(wholeAnswer()));
  const changed = wholeAnswer();
  change(changed);
  const after = keysOf(foldedAnswer(changed));
  expect(ENDED_PLANS.filter((plan) => after[plan] !== before[plan])).toEqual(["old"]);
  expect(planDetails(changed, ["old"]).old!.key).toBe(after.old!);
});

test("the figures of a settled plan count a shared agent once", () => {
  const { settledPlans } = slimAnswer(wholeAnswer());
  expect(settledPlans.old).toEqual({
    key: expect.any(String), span: { start: "2025-01-02T10:00:00.000Z", end: "2025-01-02T10:30:00.000Z" }, tasksDone: 1, tasksTotal: 2, openPoints: 1,
    tokens: { input: 2, output: 4, cacheWrite: 6, cacheRead: 8 }, cost: 2,
  });
  // `older` lost its one agent to the plan that agent names first.
  expect(settledPlans.older).toMatchObject({ tasksDone: 1, tasksTotal: 1, openPoints: 0, tokens: null, cost: null });
});

test("figures are unknown where one agent's are, and a span is open while one of its nodes is", () => {
  const whole = wholeAnswer();
  Object.assign(whole.graph.nodes.find(({ id }) => id === "shared")!, { cost: null, span: { start: "2025-01-02T09:00:00.000Z", end: null } });
  expect(slimAnswer(whole).settledPlans.old).toMatchObject({ cost: null, tokens: { input: 2 }, span: { start: "2025-01-02T09:00:00.000Z", end: null } });
});

test("details leave out unknown ids and plans that have not ended", () => {
  const whole = wholeAnswer();
  expect(planDetails(whole, ["new", "nope", "idea-1"])).toEqual({});
});
