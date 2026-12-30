import { expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { lookBrainstorm, openBrainstorm } from "./brainstorm.ts";
import { recordGraph } from "./brainstorm-graph.ts";
import { FactoryError } from "../base/util.ts";
import { goalLinksOf } from "../wave-graph/goal-links.ts";

const newRepo = (): string => mkdtempSync(join(tmpdir(), "brainstorm-repo-"));
const openQuestion = { title: "p", text: "" };

test("a question is answered exactly while a live decision's from names it: on add, edit and purge of the decision", async () => {
  const brainstorm = await openBrainstorm(newRepo());
  const { logs } = brainstorm;
  const statuses = async () => recordGraph((await lookBrainstorm(brainstorm)).logs).nodes.filter((node) => node.kind === "question").map((node) => node.status);
  await logs.question.add(openQuestion, "supervisor");
  await logs.question.add(openQuestion, "supervisor");
  expect(await statuses()).toEqual(["open", "open"]);

  const decision = await logs.decision.add({ title: "d", text: "", from: ["question-1"] }, "user");
  expect(await statuses()).toEqual(["answered", "open"]);
  await logs.decision.edit(decision.id, { from: ["question-2"] }, "user", decision.seq);
  expect(await statuses()).toEqual(["open", "answered"]);
  await logs.decision.purge(decision.id, "user");
  expect(await statuses()).toEqual(["open", "open"]);
});

test("a lines field sent as one string is refused, naming the field and one valid call that then succeeds", async () => {
  const brainstorm = await openBrainstorm(newRepo());
  const tool = brainstorm.role("supervisor").tool("brainstorm");
  const call = { record: "specification", op: "add", data: { plan_name: "p", title: "feat: s", today: "first\nsecond" } };

  const refused = await tool.execute("call-1", call);
  expect(refused.isError).toBe(true);
  const message = refused.content[0]!.text;
  expect(message).toContain("today");
  expect(await brainstorm.logs.specification.state()).toEqual([]);

  const validCall = JSON.parse(message.slice(message.indexOf("{")));
  expect(validCall.data.today).toEqual(["first", "second"]);
  expect((await tool.execute("call-2", validCall)).isError).toBeUndefined();
  expect((await brainstorm.logs.specification.state()).map((item) => item.today)).toEqual([["first", "second"]]);
});

test("a question's stored state of an older store is ignored", async () => {
  const brainstorm = await openBrainstorm(newRepo());
  const stored = { seq: 1, at: "", by: "user", op: "add", id: "question-1", data: { ...openQuestion, from: [], state: "answered" } };
  writeFileSync(brainstorm.logs.question.file, `${JSON.stringify(stored)}\n`);
  expect(recordGraph((await lookBrainstorm(brainstorm)).logs).nodes.map((node) => node.status)).toEqual(["open"]);
});

test("no role writes links of a plan", async () => {
  const brainstorm = await openBrainstorm(newRepo());
  const { logs } = brainstorm;
  await logs.plan.add({ plan_name: "first", approved: "no" }, "user");
  const second = await logs.plan.add({ plan_name: "second", approved: "no" }, "user");
  for (const role of ["user", "supervisor"] as const) {
    const call = { record: "plan", op: "edit", id: second.id, based_on_seq: second.seq, data: { after: ["plan-1"] } };
    expect((await brainstorm.role(role).tool("brainstorm").execute("call", call)).isError).toBe(true);
  }
  expect(await logs.plan.get(second.id)).toEqual(second);
});

test("a started plan's approval is history: approved no is refused, its other fields still edit", async () => {
  const { logs } = await openBrainstorm(newRepo());
  await logs.plan.add({ plan_name: "first", approved: "yes" }, "user");
  const approved = await logs.plan.add({ plan_name: "second", approved: "yes" }, "user");
  const started = await logs.plan.edit(approved.id, { factory_plans: ["repo/second"] }, "factory", approved.seq);
  await expect(logs.plan.edit(started.id, { approved: "no" }, "user", started.seq)).rejects.toMatchObject({ code: "refused" });
  expect(await logs.plan.get(started.id)).toEqual(started);
  expect((await logs.plan.edit(started.id, { priority: 2 }, "user", started.seq)).priority).toBe(2);
});

test("a supervisor's commit message on a started plan replaces the architect's; a faulty or half one is refused and changes nothing", async () => {
  const brainstorm = await openBrainstorm(newRepo());
  const { logs } = brainstorm;
  const added = await logs.plan.add({ plan_name: "p", approved: "yes" }, "user");
  const started = await logs.plan.edit(added.id, { factory_plans: ["repo/p"] }, "factory", added.seq);
  const write = (seq: number, data: Record<string, string>) => brainstorm.role("supervisor").tool("brainstorm").execute("call", { record: "plan", op: "edit", id: added.id, based_on_seq: seq, data });
  const body = "Plans landed without a reason. They carry one now.";
  expect((await write(started.seq, { commit_title: "feat: only a title" })).isError).toBe(true);
  expect((await write(started.seq, { commit_body: body })).isError).toBe(true);

  const byArchitect = await logs.plan.edit(added.id, { commit_title: "feat: a", commit_body: "One. Two." }, "architect", started.seq);
  const faulty: Record<string, string>[] = [{ commit_title: "feat: build specification-12" }, { commit_title: `feat: ${"long ".repeat(20)}` }, { commit_body: "It ends plan-3." }, { commit_body: "" }];
  for (const data of faulty) expect((await write(byArchitect.seq, data)).isError).toBe(true);
  expect(await logs.plan.get(added.id)).toEqual(byArchitect);

  expect((await write(byArchitect.seq, { commit_title: "feat: b", commit_body: body })).isError).toBeUndefined();
  expect(await logs.plan.get(added.id)).toMatchObject({ commit_title: "feat: b", commit_body: body });
});

test("a draft is parked and unparked; parking an approved or started plan and approving a parked one are refused and change nothing", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const draft = await logs.plan.add({ plan_name: "draft", approved: "no" }, "user");
  expect(draft.parked).toBe("no");
  const parked = await logs.plan.edit(draft.id, { parked: "yes" }, "user", draft.seq);
  expect(parked.parked).toBe("yes");
  const approved = await logs.plan.add({ plan_name: "approved", approved: "yes" }, "user");
  const unstarted = await logs.plan.add({ plan_name: "started", approved: "yes" }, "user");
  const started = await logs.plan.edit(unstarted.id, { factory_plans: ["repo/started"] }, "factory", unstarted.seq);

  const before = readFileSync(logs.plan.file, "utf8");
  for (const plan of [approved, started]) {
    await expect(logs.plan.edit(plan.id, { parked: "yes" }, "user", plan.seq)).rejects.toMatchObject({ code: "refused" });
  }
  await expect(logs.plan.edit(parked.id, { approved: "yes" }, "user", parked.seq)).rejects.toMatchObject({ code: "refused" });
  expect(readFileSync(logs.plan.file, "utf8")).toBe(before);

  const unparked = await logs.plan.edit(parked.id, { parked: "no" }, "user", parked.seq);
  expect(unparked.parked).toBe("no");
});

test("a started plan's rename is refused, an unstarted one's is not; the unchanged name is no rename", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const added = await logs.plan.add({ plan_name: "first", approved: "yes" }, "user");
  const renamed = await logs.plan.edit(added.id, { plan_name: "second" }, "user", added.seq);
  expect(renamed.plan_name).toBe("second");

  const started = await logs.plan.edit(added.id, { factory_plans: ["repo/second"] }, "factory", renamed.seq);
  await expect(logs.plan.edit(added.id, { plan_name: "third" }, "user", started.seq)).rejects.toMatchObject({ code: "refused" });
  expect(await logs.plan.get(added.id)).toEqual(started);
  expect((await logs.plan.edit(added.id, { plan_name: "second", priority: 2 }, "user", started.seq)).priority).toBe(2);
});

test("a rename to the name of a started plan is refused and moves no specification", async () => {
  const { logs } = await openBrainstorm(newRepo());
  await logs.plan.add({ plan_name: "taken", approved: "yes", factory_plans: ["repo/taken"] }, "factory");
  const waiting = await logs.plan.add({ plan_name: "waiting", approved: "yes" }, "user");
  await logs.specification.add({ plan_name: "waiting", title: "feat: a", today: [], requirements: [], constraints: [] }, "user");

  await expect(logs.plan.edit(waiting.id, { plan_name: "taken" }, "user", waiting.seq)).rejects.toMatchObject({ code: "refused" });
  expect(await logs.plan.get(waiting.id)).toEqual(waiting);
  expect((await logs.specification.state()).map((specification) => specification.plan_name)).toEqual(["waiting"]);
});

test("two edits at once that would close a loop together leave no loop", async () => {
  const repo = newRepo();
  const { logs } = await openBrainstorm(repo, "session-a");
  const other = await openBrainstorm(repo, "session-b");
  const first = await logs.specification.add({ plan_name: "p", title: "feat: a" }, "user");
  const second = await logs.specification.add({ plan_name: "p", title: "feat: b" }, "user");
  const writes = await Promise.allSettled([
    logs.specification.edit(first.id, { after: [second.id] }, "user", first.seq),
    other.logs.specification.edit(second.id, { after: [first.id] }, "user", second.seq),
  ]);
  expect(writes.map((write) => write.status).toSorted()).toEqual(["fulfilled", "rejected"]);
  expect((await logs.specification.state()).flatMap((item) => item.after)).toHaveLength(1);
});

test("a plan record stored without after still reads and edits", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const stored = { seq: 1, at: "", by: "user", op: "add", id: "plan-1", data: { plan_name: "old", approved: "no", architect: "no", factory_plans: [], priority: 0, from: [], sessions: [] } };
  writeFileSync(logs.plan.file, `${JSON.stringify(stored)}\n`);
  const [old] = await logs.plan.state();
  expect(old!.after).toBeUndefined();
  expect((await logs.plan.edit("plan-1", { approved: "yes" }, "user", 1)).approved).toBe("yes");
});

/** Goals `base` and `free` of the plan p, `middle` of q on `base`, `last` of r on `middle`: r waits for q, q for p. */
async function chainedGoals() {
  const { logs } = await openBrainstorm(newRepo());
  const plan = await logs.plan.add({ plan_name: "r", approved: "no" }, "user");
  const goal = (plan_name: string, after: string[]) => logs.specification.add({ plan_name, title: "feat: s", after }, "user");
  const base = await goal("p", []);
  const middle = await goal("q", [`${base.id}: its store`]);
  const last = await goal("r", [middle.id]);
  const free = await goal("p", []);
  return { logs, plan, base, middle, last, free };
}

type ChainedGoals = Awaited<ReturnType<typeof chainedGoals>>;
const REFUSED_LINK_WRITES: { name: string; write: (goals: ChainedGoals) => Promise<unknown> }[] = [
  { name: "a link that closes a loop of goals", write: ({ logs, base, last }) => logs.specification.edit(base.id, { after: [last.id] }, "user", base.seq) },
  { name: "a link that closes a loop of plans", write: ({ logs, middle, free }) => logs.specification.edit(free.id, { after: [middle.id] }, "user", free.seq) },
  { name: "a new goal that closes a loop of plans", write: ({ logs, last }) => logs.specification.add({ plan_name: "p", title: "feat: s", after: [last.id] }, "user") },
  { name: "a plan name that closes a loop of plans", write: ({ logs, last }) => logs.specification.edit(last.id, { plan_name: "p" }, "user", last.seq) },
  { name: "a plan's rename that closes a loop of plans", write: ({ logs, plan }) => logs.plan.edit(plan.id, { plan_name: "p" }, "user", plan.seq) },
  {
    name: "a batch that ends in a loop of goals",
    write: ({ logs, base, last }) => logs.specification.appendWith(() => [{ op: "edit", id: base.id, data: { priority: 1 } }, { op: "edit", id: base.id, data: { after: [last.id] } }], "user"),
  },
];

for (const { name, write } of REFUSED_LINK_WRITES) test(`${name} is refused and nothing is stored`, async () => {
  const goals = await chainedGoals();
  const stored = () => [goals.logs.plan, goals.logs.specification].map((log) => readFileSync(log.file, "utf8"));
  const before = stored();
  await expect(write(goals)).rejects.toMatchObject({ code: "refused" });
  expect(stored()).toEqual(before);
});

test("a batch of link changes is stored when it is valid at its end, whatever holds between two of them", async () => {
  const { logs, base, middle } = await chainedGoals();
  await logs.specification.appendWith(
    () => [
      { op: "edit", id: base.id, data: { after: [middle.id] } },
      { op: "edit", id: middle.id, data: { after: [] } },
      { op: "edit", id: middle.id, data: { priority: 1 } },
    ],
    "user",
  );
  expect((await logs.specification.state()).slice(0, 2).map((goal) => goal.after)).toEqual([[middle.id], []]);
});

test("a goal whose link names a deleted goal still takes an edit of another field", async () => {
  const { logs, base, middle } = await chainedGoals();
  await logs.specification.purge(base.id, "user");
  expect((await logs.specification.edit(middle.id, { priority: 2 }, "user", middle.seq)).priority).toBe(2);
});

test("a specification stored without after keeps the links its from names until after is first written", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const values = { plan_name: "p", title: "feat: s", repo: "", today: [], requirements: [], constraints: [], estimate: "", priority: 0, sessions: [] };
  const stored = [[], ["specification-1"]].map((from, index) => ({ seq: index + 1, at: "", by: "user", op: "add", id: `specification-${index + 1}`, data: { ...values, from } }));
  writeFileSync(logs.specification.file, stored.map((action) => `${JSON.stringify(action)}\n`).join(""));
  const linkedIds = async () => {
    const goals = await logs.specification.state();
    return goalLinksOf(goals[1]!, goals).map((link) => link.id);
  };

  expect(await linkedIds()).toEqual(["specification-1"]);
  const edited = await logs.specification.edit("specification-2", { priority: 1 }, "user", 2);
  expect(await linkedIds()).toEqual(["specification-1"]);
  await logs.specification.edit("specification-2", { after: [] }, "user", edited.seq);
  expect(await linkedIds()).toEqual([]);
});

test("from names live items of any brainstorm log; unknown ids are refused and write nothing", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const idea = await logs.idea.add({ title: "i", text: "" }, "user");
  const question = await logs.question.add(openQuestion, "user");
  const decision = await logs.decision.add({ title: "d", text: "" }, "user");
  const plan = await logs.plan.add({ plan_name: "p", approved: "no" }, "user");
  const specification = await logs.specification.add({ plan_name: "p", title: "s" }, "user");
  expect([idea, question, decision, plan, specification].map((item) => item.from)).toEqual([[], [], [], [], []]);

  const files = Object.values(logs).map((log) => log.file);
  const contents = () => files.map((file) => (existsSync(file) ? readFileSync(file, "utf8") : ""));
  const cases: { write: (from: string[]) => Promise<{ from: string[] }> }[] = [
    { write: (from) => logs.idea.add({ title: "i", text: "", from }, "user") },
    { write: (from) => logs.question.add({ ...openQuestion, from }, "user") },
    { write: (from) => logs.decision.add({ title: "d", text: "", from }, "user") },
    { write: (from) => logs.plan.add({ plan_name: "q", approved: "no", from }, "user") },
    { write: (from) => logs.specification.add({ plan_name: "p", title: "s", from }, "user") },
    { write: (from) => logs.idea.edit(idea.id, { from }, "user", idea.seq) },
    { write: (from) => logs.question.edit(question.id, { from }, "user", question.seq) },
    { write: (from) => logs.decision.edit(decision.id, { from }, "user", decision.seq) },
    { write: (from) => logs.plan.edit(plan.id, { from }, "user", plan.seq) },
    { write: (from) => logs.specification.edit(specification.id, { from }, "user", specification.seq) },
  ];
  for (const { write } of cases) {
    for (const unknown of ["idea-9", "task-1"]) {
      const before = contents();
      const writing = write(["idea-1", unknown]);
      await expect(writing).rejects.toBeInstanceOf(FactoryError);
      await expect(writing).rejects.toMatchObject({ code: "invalid" });
      expect(contents()).toEqual(before);
    }
  }
  for (const { write } of cases) {
    const from = ["idea-1", "question-1", "decision-1", "plan-1", "specification-1"];
    expect((await write(from)).from).toEqual(from);
  }
});
