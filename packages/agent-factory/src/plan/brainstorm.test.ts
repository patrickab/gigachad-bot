import { expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { lookBrainstorm, openBrainstorm } from "./brainstorm.ts";
import { recordGraph } from "./brainstorm-graph.ts";
import { planLinksOf } from "./plan-links.ts";
import { FactoryError } from "../base/util.ts";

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

test("a refused after writes nothing, on add and on edit; an accepted one is stored whole", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const first = await logs.plan.add({ plan_name: "first", approved: "no" }, "user");
  const second = await logs.plan.add({ plan_name: "second", approved: "no", after: ["plan-1: its store"] }, "user");
  expect(second.after).toEqual(["plan-1: its store"]);

  const before = readFileSync(logs.plan.file, "utf8");
  await expect(logs.plan.add({ plan_name: "third", approved: "no", after: ["plan-9"] }, "user")).rejects.toMatchObject({ code: "refused" });
  await expect(logs.plan.edit(first.id, { after: ["plan-2"] }, "user", first.seq)).rejects.toMatchObject({ code: "refused" });
  expect(readFileSync(logs.plan.file, "utf8")).toBe(before);
});

test("a started plan's links and approval are history: after and approved no are refused, its other fields still edit", async () => {
  const { logs } = await openBrainstorm(newRepo());
  await logs.plan.add({ plan_name: "first", approved: "yes" }, "user");
  const approved = await logs.plan.add({ plan_name: "second", approved: "yes" }, "user");
  const started = await logs.plan.edit(approved.id, { factory_plans: ["repo/second"] }, "factory", approved.seq);
  for (const changes of [{ after: ["plan-1"] }, { after: [] }, { approved: "no" as const }]) {
    await expect(logs.plan.edit(started.id, changes, "user", started.seq)).rejects.toMatchObject({ code: "refused" });
  }
  expect(await logs.plan.get(started.id)).toEqual(started);
  expect((await logs.plan.edit(started.id, { priority: 2 }, "user", started.seq)).priority).toBe(2);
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
  const first = await logs.plan.add({ plan_name: "first", approved: "no" }, "user");
  const second = await logs.plan.add({ plan_name: "second", approved: "no" }, "user");
  const writes = await Promise.allSettled([
    logs.plan.edit(first.id, { after: [second.id] }, "user", first.seq),
    other.logs.plan.edit(second.id, { after: [first.id] }, "user", second.seq),
  ]);
  expect(writes.map((write) => write.status).toSorted()).toEqual(["fulfilled", "rejected"]);
  expect((await logs.plan.state()).flatMap(planLinksOf)).toHaveLength(1);
});

test("a plan record stored without after still reads and edits", async () => {
  const { logs } = await openBrainstorm(newRepo());
  const stored = { seq: 1, at: "", by: "user", op: "add", id: "plan-1", data: { plan_name: "old", approved: "no", architect: "no", factory_plans: [], priority: 0, from: [], sessions: [] } };
  writeFileSync(logs.plan.file, `${JSON.stringify(stored)}\n`);
  const [old] = await logs.plan.state();
  expect(planLinksOf(old!)).toEqual([]);
  expect((await logs.plan.edit("plan-1", { approved: "yes" }, "user", 1)).approved).toBe("yes");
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
