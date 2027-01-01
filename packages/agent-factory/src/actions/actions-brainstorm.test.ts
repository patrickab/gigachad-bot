/** The brainstorm namespace (`actions-brainstorm.ts`) and plan approval and landing across repositories, over the fixture of `core-test-kit.ts`. */
import { afterEach, beforeEach, expect, mock, spyOn, type Mock } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { readToolFailures } from "../agents/tool-failures.ts";
import { supervisorBindingPath } from "../agents/tool-server.ts";
import { supervisorBrainstormTool } from "./brainstorm-session.ts";
import { ANSWER_VERSIONS, BRAINSTORM_RECORDS, type BrainstormSlimAnswer } from "../answers.ts";
import { brainstormSession, brainstormStore, findBrainstorm, openBrainstorm } from "../plan/brainstorm.ts";
import { callAction } from "../core.ts";
import { caseSerial, caseTests, expectError, factoryGit, failure, git } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, PLAN_COMMIT, useCoreFixture } from "../task/core-test-kit.ts";
import { commit } from "../wave/wave-test-kit.ts";
import { appendArchitectEvent } from "../plan/architect.ts";
import { isPlanLanded } from "../plan/plan-store.ts";
import { startApprovedPlan } from "../plan/plan-approval.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { landFinishedPlan } from "../plan/plan-stage.ts";
import { landPlanStore } from "../views/plan-card.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, listWaves, readWave, waveSlotDependencies } from "../wave/wave-store.ts";
import { memoryStoreRoot } from "../base/store.ts";
import type { Item } from "memory-store";
import { factoryHome } from "../base/home.ts";
import { acquireSlot } from "../pool/pi-slots.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";

useCoreFixture();
const test = caseTests();

// The waves are declared and updated without their runners: each would start an orchestrator no test here looks at.
let pokeWaveRunner: Mock<typeof waveStore.pokeWaveRunner>;
beforeEach(() => {
  pokeWaveRunner = spyOn(waveStore, "pokeWaveRunner").mockResolvedValue();
  spyOn(waveStore, "pokeWave").mockResolvedValue(true);
});
afterEach(() => mock.restore());

type LogView = { seq: number; items: Item[] };
type BrainstormView = { repo: string; store: string; logs: Record<string, LogView>; graph: { nodes: { id: string; status: string }[] } };

const call = async (repo: string, tool: string, args: Record<string, unknown>) => {
  const [record, op] = tool.split("_");
  const { id, based_on_seq, ...data } = args;
  return ((await callAction("brainstorm.call", { repo, record, op, id, based_on_seq, data }, { origin: "view-session" })) as { item: Item | null }).item;
};

test("the notice of a done architect turn holds its proposals and needs an answer only with a goal conflict", async () => {
  const conflict = { goals: ["specification-1", "specification-2"], conflict: "both own the parser" };
  const noticeOf = async (handedOver: { proposals?: string[]; goal_conflicts?: (typeof conflict)[] }) => {
    const [store, origin] = [`team/plan-${caseSerial()}-${crypto.randomUUID()}`, crypto.randomUUID()];
    await appendArchitectEvent(store, { kind: "turn", id: "turn-1", origin });
    await appendArchitectEvent(store, { kind: "end", id: "turn-1", state: "done", decisions: [], specifications: [], ...handedOver });
    const { notices } = await callAction("notices.pending", { origin });
    expect(notices).toHaveLength(1);
    return notices[0]!;
  };

  expect((await noticeOf({})).needsAnswer).toBe(false);
  expect(await noticeOf({ proposals: ["split alpha"] })).toMatchObject({ needsAnswer: false, brief: expect.stringContaining("split alpha") });
  const withConflict = await noticeOf({ proposals: ["split alpha"], goal_conflicts: [conflict] });
  expect(withConflict.needsAnswer).toBe(true);
  for (const part of ["split alpha", "specification-1, specification-2", "both own the parser", "owner decides"]) expect(withConflict.brief).toContain(part);
});

test("brainstorm.call writes as the user and brainstorm.get answers every log in priority order", async () => {
  const repo = makeRepo();
  const brainstorm = await openBrainstorm(repo);
  const question = await call(repo, "question_add", { title: "p", text: "t" });
  const decision = await call(repo, "decision_add", { title: "d", text: "t", from: [question?.id] });
  const low = await call(repo, "idea_add", { title: "low", text: "t", priority: 1 });
  const high = await call(repo, "idea_add", { title: "high", text: "t", priority: 5 });
  expect([question?.id, decision?.id, low?.id, high?.id]).toEqual(["question-1", "decision-1", "idea-1", "idea-2"]);

  const view = (await callAction("brainstorm.get", { repo })) as BrainstormView;
  expect(view.repo).toBe(repo);
  expect(view.store).toBe(`${basename(repo)}/brainstorm`);
  for (const [name, log] of Object.entries(view.logs)) {
    const file = brainstorm.logs[name as keyof typeof brainstorm.logs].file;
    const lines = existsSync(file) ? readFileSync(file, "utf8").split("\n").filter(Boolean) : [];
    const lastSeq = lines.length === 0 ? 0 : (JSON.parse(lines.at(-1) as string) as { seq: number }).seq;
    expect(log.seq).toBe(lastSeq);
    expect(log.items.every((item) => item.by === "user")).toBe(true);
  }
  expect(view.graph.nodes.find((node) => node.id === question?.id)?.status).toBe("answered");
  expect(view.logs.idea.items.map((item) => item.title)).toEqual(["high", "low"]);
  const scratch = await call(repo, "idea_add", { title: "scratch", text: "t" });
  expect(await call(repo, "idea_purge", { id: scratch?.id })).toBeNull();
});

test("brainstorm.call refuses a plan choice other than yes or no and takes every other field as before", async () => {
  const repo = makeRepo();
  const brainstorm = await openBrainstorm(repo);
  for (const field of ["architect", "approved", "parked"]) {
    await expectError(call(repo, "plan_add", { plan_name: "p", approved: "no", [field]: "maybe" }), "invalid");
  }
  expect(await brainstorm.logs.plan.state()).toEqual([]);

  const plan = await call(repo, "plan_add", { plan_name: "p", approved: "no", architect: "yes", priority: 2 });
  expect(plan).toMatchObject({ plan_name: "p", architect: "yes", priority: 2 });
});

test("brainstorm.get with foldEnded keeps the long texts, and brainstorm.details leaves out an unknown plan", async () => {
  const repo = makeRepo();
  await openBrainstorm(repo);
  await call(repo, "idea_add", { title: "i", text: "long" });
  const slim = (await callAction("brainstorm.get", { repo, foldEnded: true })) as BrainstormSlimAnswer;
  expect(slim.logs.idea.items[0]).toHaveProperty("text", "long");
  expect(slim.settledPlans).toEqual({});
  expect(await callAction("brainstorm.details", { repo, plans: ["plan-99"] })).toEqual({ version: ANSWER_VERSIONS["brainstorm.details"], plans: {} });
});

test("brainstorm.get leaves out an ended plan's specification texts only for a caller that asks for it", async () => {
  const repo = await approvalRepo("ended-texts");
  const brainstorm = await openBrainstorm(repo);
  const texts = { today: ["now"], requirements: ["then"], constraints: ["never"] };
  await brainstorm.logs.specification.add(specification("p", "feat: a", texts), "user");
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");
  await startApprovedPlan(repo, "p", {});
  const [wave] = await planWaves(repo, `${basename(repo)}/p`);
  await callAction("waves.cancel", { id: wave!.id }, { cwd: repo });
  const specificationOf = async (params: object) => {
    const answer = (await callAction("brainstorm.get", { repo, foldEnded: true, ...params })) as BrainstormSlimAnswer;
    expect(Object.keys(answer.settledPlans)).toEqual(["plan-1"]);
    return answer.logs.specification.items[0]!;
  };

  expect(await specificationOf({})).toMatchObject(texts);
  const folded = await specificationOf({ foldSpecificationTexts: true });
  expect(folded.title).toBe("feat: a");
  for (const field of Object.keys(texts)) expect(folded).not.toHaveProperty(field);
});

test("brainstorm.get without a store is not_found, and brainstorm.call refuses ops the user lacks and stale edits", async () => {
  await expectError(callAction("brainstorm.get", { repo: makeRepo(true, "bare") }), "not_found");

  const repo = makeRepo();
  const brainstorm = await openBrainstorm(repo);
  await brainstorm.logs.idea.add({ title: "i", text: "t" }, "user");
  await brainstorm.logs.idea.edit("idea-1", { title: "j" }, "user", 1);
  const cases = [
    { record: "idea", op: "list", code: "invalid" },
    { record: "idea", op: "remove", id: "idea-1", code: "invalid" },
    { record: "idea", op: "edit", id: "idea-1", data: { title: "k" }, code: "invalid" },
    { record: "nope", op: "add", data: { title: "k" }, code: "invalid" },
    { record: "idea", op: "edit", id: "idea-1", based_on_seq: 1, data: { title: "k" }, code: "refused" },
  ] as const;
  for (const { code, ...params } of cases) {
    const before = readFileSync(brainstorm.logs.idea.file, "utf8");
    expect((await failure(callAction("brainstorm.call", { repo, ...params }, { origin: "view-session" }))).code).toBe(code);
    expect(readFileSync(brainstorm.logs.idea.file, "utf8")).toBe(before);
  }
});

/** A registered repository `name`. */
async function approvalRepo(name: string): Promise<string> {
  const repo = makeRepo(true, name);
  await callAction("repos.add", {}, { cwd: repo });
  return repo;
}

const specification = (planName: string, title: string, extra: Record<string, unknown> = {}) => ({ plan_name: planName, title, today: [], requirements: [`REQ ${title}`], constraints: [], ...extra });
const planWaves = async (repo: string, store: string) => (await listWaves({ repo })).filter((wave) => wave.declaration.plan === store).map((wave) => wave.declaration);

test("approving a plan through brainstorm.call creates its store and declares a wave per specification, once", async () => {
  const repo = await approvalRepo("approved");
  const brainstorm = await openBrainstorm(repo);
  const a = await brainstorm.logs.specification.add(specification("p", "feat: a"), "user");
  await brainstorm.logs.specification.add(specification("p", "feat: b", { after: [a.id] }), "user");
  const plan = await brainstorm.logs.plan.add({ plan_name: "p", approved: "no" }, "user");

  await callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data: { approved: "yes" } }, { origin: "view-session" });
  const store = `${basename(repo)}/p`;
  expect((await readPlanState(store))?.brainstormRepo).toBe(repo);
  expect((await brainstorm.logs.plan.state())[0].factory_plans).toEqual([store]);
  const waves = await planWaves(repo, store);
  const waveOf = (id: string) => waves.find((wave) => wave.specifications?.includes(id))!;
  expect(waves.map((wave) => [wave.tag, wave.specifications])).toEqual([
    ["p/specification-1", ["specification-1"]],
    ["p/specification-2", ["specification-2"]],
  ]);
  expect([waveOf("specification-1").isQueued, waveOf("specification-2").isQueued]).toEqual([undefined, true]);
  expect(new Set(pokeWaveRunner.mock.calls.map(([waveId]) => waveId))).toEqual(new Set(waves.map((wave) => wave.id)));

  const edited = (await callAction("brainstorm.call", { repo, record: "specification", op: "edit", id: a.id, based_on_seq: a.seq, data: { priority: 3 } }, { origin: "view-session" })) as { started: { declared: string[] } };
  expect(edited.started.declared).toEqual([]);
  expect(await planWaves(repo, store)).toHaveLength(2);
});

test("approving a plan whose goals link to a plan that has not landed starts it", async () => {
  const repo = await approvalRepo("linked-plans");
  const brainstorm = await openBrainstorm(repo);
  await brainstorm.logs.plan.add({ plan_name: "dependency", approved: "no" }, "user");
  const dependency = await brainstorm.logs.specification.add(specification("dependency", "feat: d"), "user");
  await brainstorm.logs.specification.add(specification("p", "feat: a", { after: [`${dependency.id}: needs its API`] }), "user");
  const plan = await brainstorm.logs.plan.add({ plan_name: "p", approved: "no" }, "user");

  const approved = (await callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data: { approved: "yes" } }, { origin: "view-session" })) as { item: Item; started: { declared: string[] } };

  expect(approved.started.declared).toEqual(["p/specification-2"]);
  expect((await listWaves({ repo })).map(({ fold }) => fold.stage)).toEqual(["queued"]);
});

/** Plan `p`, approved, whose one goal links to the goal of the started plan `q`, whose wave is at work. */
async function linkedPlans(name: string) {
  const repo = await approvalRepo(name);
  const brainstorm = await openBrainstorm(repo);
  const upstreamGoal = await brainstorm.logs.specification.add(specification("q", "feat: upstream"), "user");
  const goal = await brainstorm.logs.specification.add(specification("p", "feat: dependent", { after: [upstreamGoal.id] }), "user");
  for (const planName of ["q", "p"]) {
    await brainstorm.logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
    await startApprovedPlan(repo, planName, {});
  }
  const waveOf = async (planName: string) => (await planWaves(repo, `${basename(repo)}/${planName}`))[0]!;
  const [upstream, wave] = [await waveOf("q"), await waveOf("p")];
  // A wave without any event counts as one whose start was cut off, which every start of its plan pokes.
  await appendWaveEvent(wave.id, { kind: "stage", stage: "queued", reason: null });
  const removeLink = async () =>
    (await callAction("brainstorm.call", { repo, record: "specification", op: "edit", id: goal.id, based_on_seq: goal.seq, data: { after: [] } }, { origin: "view-session" })) as { item: Item; notes: string[] };
  const linksOfGoal = async () => (await brainstorm.logs.specification.get(goal.id))!.after;
  return { repo, upstream, wave, removeLink, linksOfGoal };
}

test("an edit of a goal's links through brainstorm.call wakes the wave it frees in the same call; a failure to do so is recorded and leaves the write in place", async () => {
  const { wave, removeLink, linksOfGoal } = await linkedPlans("relinked");
  const pokeWave = spyOn(waveStore, "pokeWave").mockRejectedValue(new Error("no runner starts"));

  expect(await removeLink()).toMatchObject({ item: { after: [] }, notes: [] });

  expect(pokeWave.mock.calls.map(([waveId]) => waveId)).toContain(wave.id);
  expect(await linksOfGoal()).toEqual([]);
  expect((await readToolFailures(null)).map((toolFailure) => toolFailure.error)).toContain("no runner starts");
});

test("removing a link from a merged wave tells the caller and the wave's supervisor that the upstream's code lands with its plan", async () => {
  const { repo, upstream, wave, removeLink } = await linkedPlans("kept-code");
  const checkout = join(caseDir, "merging");
  git(repo, "worktree", "add", "--quiet", "--detach", checkout, "main");
  /** `branch` brought into the plan branch `planBranch` by a merge commit, as a wave's merge does. */
  const merge = async (waveId: string, branch: string, planBranch: string) => {
    const from = git(repo, "rev-parse", planBranch);
    git(checkout, "checkout", "--quiet", "--detach", from);
    git(checkout, "merge", "--quiet", "--no-ff", "-m", "feat: merged", branch);
    await appendWaveEvent(waveId, { kind: "merge", from, to: git(checkout, "rev-parse", "HEAD"), ref: git(repo, "rev-parse", branch) });
    await appendWaveEvent(waveId, { kind: "stage", stage: "merged", reason: null });
  };
  git(checkout, "commit", "--quiet", "--allow-empty", "-m", "feat: upstream");
  git(repo, "branch", "--force", upstream.branch, git(checkout, "rev-parse", "HEAD"));
  git(repo, "branch", "--force", wave.branch, upstream.branch);
  await merge(upstream.id, upstream.branch, "q");
  await merge(wave.id, wave.branch, "p");

  const { notes } = await removeLink();

  expect(notes).toEqual([expect.stringMatching(new RegExp(`${upstream.tag} lands with plan p`))]);
  const noted = (await readWave(wave.id)).events.flatMap((event) => (event.kind === "note" ? [event.text] : []));
  expect(noted).toEqual(notes);
});

test("an approval stores the branch the session's workspace lands on, wherever the call runs, else the one checked out; no role can set it", async () => {
  const repo = await approvalRepo("targeted");
  git(repo, "branch", "release");
  const workspace = await callAction("workspaces.open", { repo, title: "plan the release", target: "release" });
  const binding = { session: "bound-session", workspace: workspace.path, boundAt: 0 };
  mkdirSync(dirname(supervisorBindingPath(binding.session)), { recursive: true });
  writeFileSync(supervisorBindingPath(binding.session), JSON.stringify(binding));
  const brainstorm = await openBrainstorm(repo);
  // Approved without a specification, each plan's start is refused, so the approval alone is looked at.
  const addPlan = (planName: string) => brainstorm.logs.plan.add({ plan_name: planName, approved: "no" }, "user");
  const edit = (plan: Item, data: Record<string, unknown>, origin: string) =>
    callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data }, { origin, cwd: caseDir });
  const approve = async (plan: Item, origin: string): Promise<Item> => {
    await expectError(edit(plan, { approved: "yes" }, origin), "refused");
    return (await brainstorm.logs.plan.get(plan.id))!;
  };

  const plan = await addPlan("viewed");
  const approved = await approve(plan, "unbound-session");
  expect([plan.target, approved.target]).toEqual(["", "main"]);
  const ownPlan = await addPlan("bound");
  expect((await approve(ownPlan, binding.session)).target).toBe("release");

  const toolPlan = await addPlan("tooled");
  const tool = supervisorBrainstormTool(brainstorm, binding.session);
  const editByTool = (seq: number, data: Record<string, unknown>) => tool.execute("call", { record: "plan", op: "edit", id: toolPlan.id, based_on_seq: seq, data });
  expect((await editByTool(toolPlan.seq, { approved: "yes" })).isError).toBeUndefined();
  const approvedByTool = (await brainstorm.logs.plan.get(toolPlan.id))!;
  expect(approvedByTool.target).toBe("release");

  expect((await editByTool(approvedByTool.seq, { target: "main" })).isError).toBe(true);
  await expectError(edit(approved, { target: "release" }, "unbound-session"), "invalid");
});

test("the tool's approval names the plan's supervisor to another session only", async () => {
  const approvalText = async (planName: string, approver: string): Promise<string> => {
    const repo = await approvalRepo(planName);
    const authored = await openBrainstorm(repo, "author-session");
    await authored.logs.specification.add(specification(planName, "feat: a"), "user");
    const plan = await authored.logs.plan.add({ plan_name: planName, approved: "no" }, "user");
    const answer = await supervisorBrainstormTool(authored, approver).execute("call", { record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data: { approved: "yes" } });
    expect(await planWaves(repo, `${basename(repo)}/${planName}`)).toHaveLength(1);
    return JSON.stringify(answer.content);
  };
  expect(await approvalText("foreign", "approving-session")).toContain("author-session");
  expect(await approvalText("own", "author-session")).not.toContain("author-session");
});

test("an edited specification changes its open wave's goal and title, and an edit is refused once its wave merged", async () => {
  const repo = await approvalRepo("edited");
  const brainstorm = await openBrainstorm(repo);
  const a = await brainstorm.logs.specification.add(specification("p", "feat: a"), "user");
  const b = await brainstorm.logs.specification.add(specification("p", "feat: b", { after: [a.id] }), "user");
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");
  await startApprovedPlan(repo, "p", {});
  const waves = await planWaves(repo, `${basename(repo)}/p`);
  const waveOf = (id: string) => waves.find((wave) => wave.specifications?.includes(id))!;
  const waveView = async (id: string) => ((await callAction("waves.get", { id: waveOf(id).id })) as { wave: { goal?: string; title: string; stage: string } }).wave;
  const edit = async (item: Item, data: Record<string, unknown>) =>
    (await callAction("brainstorm.call", { repo, record: "specification", op: "edit", id: item.id, based_on_seq: item.seq, data }, { origin: "view-session" })) as { started: { updated: string[] } };

  for (const [item, title] of [[a, "feat: a2"], [b, "feat: b2"]] as const) {
    const edited = await edit(item, { title, requirements: [`REQ ${title}`] });
    expect(edited.started.updated).toEqual([waveOf(item.id).tag]);
    const view = await waveView(item.id);
    expect(view.title).toBe(title);
    expect(view.goal).toContain(`REQ ${title}`);
  }

  await appendWaveEvent(waveOf(a.id).id, { kind: "stage", stage: "building", reason: null });
  const current = (await brainstorm.logs.specification.state()).find((item) => item.id === a.id)!;
  await edit(current, { requirements: ["REQ restarted"] });
  expect((await waveView(a.id)).stage).toBe("orchestrating");

  await appendWaveEvent(waveOf(a.id).id, { kind: "stage", stage: "merged", reason: null });
  const before = (await brainstorm.logs.specification.state()).find((item) => item.id === a.id)!;
  const goalBefore = (await waveView(a.id)).goal;
  expect((await failure(edit(before, { requirements: ["REQ late"] }))).code).toBe("refused");
  expect((await brainstorm.logs.specification.state()).find((item) => item.id === a.id)).toEqual(before);
  expect((await waveView(a.id)).goal).toBe(goalBefore);
});

test("approval refuses a plan with an unconventional title, an open question or a builds-on cycle, leaving the approval written and nothing started", async () => {
  const cases = [
    { name: "title", title: "do b", isQuestionOpen: false, isCycle: false, reasons: ["conventional"] },
    { name: "question", title: "feat: b", isQuestionOpen: true, isCycle: false, reasons: ["question-1"] },
    { name: "cycle", title: "feat: b", isQuestionOpen: false, isCycle: true, reasons: ["specification-1", "specification-2"] },
  ];
  for (const setup of cases) {
    const repo = await approvalRepo(`refused-${setup.name}`);
    const brainstorm = await openBrainstorm(repo);
    const idea = await brainstorm.logs.idea.add({ title: "i", text: "t" }, "user");
    if (setup.isQuestionOpen) await brainstorm.logs.question.add({ title: "open", text: "t", from: [idea.id] }, "user");
    const first = await brainstorm.logs.specification.add(specification("p", setup.title, { from: [idea.id] }), "user");
    if (setup.isCycle) {
      const second = await brainstorm.logs.specification.add(specification("p", "feat: c", { from: [first.id] }), "user");
      await brainstorm.logs.specification.edit(first.id, { from: [idea.id, second.id] }, "user", first.seq);
      // Only records of a release without `after` can hold a cycle, by their `from`.
      const { file } = brainstorm.logs.specification;
      writeFileSync(file, readFileSync(file, "utf8").replaceAll('"after":[],', ""));
    }
    const plan = await brainstorm.logs.plan.add({ plan_name: "p", approved: "no" }, "user");

    const refusal = await failure(callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data: { approved: "yes" } }, { origin: "view-session" }));
    expect(["refused", "invalid"]).toContain(refusal.code);
    for (const reason of setup.reasons) expect(refusal.message).toContain(reason);
    expect((await brainstorm.logs.plan.state())[0].approved).toBe("yes");
    expect(existsSync(join(memoryStoreRoot(), `${basename(repo)}/p`))).toBe(false);
    expect(await listWaves({ repo })).toEqual([]);
    if (!setup.isQuestionOpen) continue;

    await brainstorm.logs.decision.add({ title: "d", text: "t", from: ["question-1"] }, "user");
    const approved = (await brainstorm.logs.plan.state())[0];
    await callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: approved.id, based_on_seq: approved.seq, data: { approved: "yes" } }, { origin: "view-session" });
    expect(await listWaves({ repo })).toHaveLength(1);
  }
});

test("a chain across two repositories (A: s1 and s3 on s2, B: s2 on s1) runs every specification and lands the plan once it is whole, A first", async () => {
  const first = await approvalRepo("first");
  const second = await approvalRepo("second");
  const brainstorm = await openBrainstorm(first);
  const s1 = await brainstorm.logs.specification.add(specification("p", "feat: s1"), "user");
  const s2 = await brainstorm.logs.specification.add(specification("p", "feat: s2", { after: [s1.id], repo: second }), "user");
  await brainstorm.logs.specification.add(specification("p", "feat: s3", { after: [s2.id] }), "user");
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes", ...PLAN_COMMIT }, "user");
  const [firstStore, secondStore] = [`${basename(first)}/p`, `${basename(second)}/p`];
  const tagsOf = async (repo: string, store: string) => (await planWaves(repo, store)).map((wave) => wave.tag);
  /** Commits `<name>.txt` in the central worktree of the store's plan, marks the specification's wave merged and runs the plan stage. */
  const mergeWave = async (repo: string, store: string, name: string) => {
    const wave = (await planWaves(repo, store)).find((declaration) => declaration.tag === `p/specification-${name.slice(1)}`)!;
    await mergeAndLand(wave.id, await commitOnPlanCentral(store, name));
  };

  expect(await startApprovedPlan(first, "p", {})).toEqual({ declared: ["p/specification-1"], updated: [], waiting: ["specification-2", "specification-3"] });
  expect(await tagsOf(second, secondStore)).toEqual([]);

  await mergeWave(first, firstStore, "s1");
  expect(await isPlanLanded(firstStore)).toBe(false);
  expect(await tagsOf(second, secondStore)).toEqual(["p/specification-2"]);
  expect(await tagsOf(first, firstStore)).toEqual(["p/specification-1"]);

  await mergeWave(second, secondStore, "s2");
  expect(await isPlanLanded(secondStore)).toBe(false);
  expect(await isPlanLanded(firstStore)).toBe(false);
  expect((await tagsOf(first, firstStore)).toSorted()).toEqual(["p/specification-1", "p/specification-3"]);

  await mergeWave(first, firstStore, "s3");
  expect([await isPlanLanded(firstStore), await isPlanLanded(secondStore)]).toEqual([true, true]);
  const landedOf = async (store: string) => (await readPlanState(store))!.landed!;
  const [firstLanded, secondLanded] = [await landedOf(firstStore), await landedOf(secondStore)];
  expect(firstLanded.at < secondLanded.at).toBe(true);
  const [lastWave] = await planWaves(first, firstStore);
  await landFinishedPlan((await readWave(lastWave.id)).fold, landPlanStore);
  expect([await landedOf(firstStore), await landedOf(secondStore)]).toEqual([firstLanded, secondLanded]);
  const { target } = firstLanded;
  for (const name of ["s1", "s3"]) expect(git(first, "show", `${target}:${name}.txt`)).toBe(name);
});

/** A plan `planName` of two repositories: specification-1 in the first, specification-2 in the second building on it; approved and started. */
async function crossRepoPlan(planName: string) {
  const first = await approvalRepo(`${planName}-first`);
  const second = await approvalRepo(`${planName}-second`);
  const brainstorm = await openBrainstorm(first);
  const a = await brainstorm.logs.specification.add(specification(planName, "feat: a"), "user");
  await brainstorm.logs.specification.add(specification(planName, "feat: b", { after: [a.id], repo: second }), "user");
  await brainstorm.logs.plan.add({ plan_name: planName, approved: "yes", ...PLAN_COMMIT }, "user");
  await startApprovedPlan(first, planName, {});
  const firstStore = `${basename(first)}/${planName}`;
  const [waveA] = await planWaves(first, firstStore);
  return { first, second, firstStore, secondStore: `${basename(second)}/${planName}`, waveA };
}

test("a cross-repository dependent's wave goal names the dependency's .deps path, repository and merged commit", async () => {
  const { first, second, secondStore, waveA } = await crossRepoPlan("located");
  const mergedCommit = "0123456789abcdef0123456789abcdef01234567";
  await appendWaveEvent(waveA.id, { kind: "merge", from: "f".repeat(40), to: mergedCommit });
  await appendWaveEvent(waveA.id, { kind: "stage", stage: "merged", reason: null });

  expect((await startApprovedPlan(first, "located", {})).declared).toEqual(["located/specification-2"]);
  const [waveB] = await planWaves(second, secondStore);
  const goal = ((await callAction("waves.get", { id: waveB.id })) as { wave: { goal: string } }).wave.goal;
  for (const location of [`.deps/${basename(first)}`, mergedCommit, first]) expect(goal).toContain(location);
  expect((await startApprovedPlan(first, "located", {})).updated).toEqual([]);
});

/** Commits `<name>.txt` on the central branch of the store's plan through its worktree; answers the tips before and after, as a wave's merge records them. */
async function commitOnPlanCentral(store: string, name: string): Promise<{ from: string; to: string }> {
  const { worktree } = (await readPlanState(store))!;
  const from = git(worktree, "rev-parse", "HEAD");
  return { from, to: commit(worktree, `${name}.txt`, `${name}\n`, `feat: ${name}`) };
}

/** Marks the wave merged at `merge` and runs its plan stage. */
async function mergeAndLand(waveId: string, merge: { from: string; to: string }): Promise<void> {
  await appendWaveEvent(waveId, { kind: "merge", ...merge });
  await appendWaveEvent(waveId, { kind: "stage", stage: "merged", reason: null });
  await landFinishedPlan((await readWave(waveId)).fold, landPlanStore);
}

test("a dependent wave's slots see the built-on repository's merged commit read-only at .deps, unmoved by later merges, and the plan lands on both targets", async () => {
  const { first, second, firstStore, secondStore, waveA } = await crossRepoPlan("linked");
  const merged = await commitOnPlanCentral(firstStore, "built-on");
  await mergeAndLand(waveA.id, merged);
  const [waveB] = await planWaves(second, secondStore);
  expect(waveB.dependencies).toEqual([{ repo: first, commit: merged.to }]);
  /** Leases a slot as wave B's agents do and reads its link to the first repository. */
  const dependencyInSlot = async () => {
    const wave = (await readWave(waveB.id)).declaration;
    const lease = (await acquireSlot({ repo: second, checkout: { commit: wave.base }, dependencies: waveSlotDependencies(wave), owner: { kind: "wave", id: wave.id }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
    try {
      const link = join(lease.slot.dir, ".deps", basename(first));
      const isWritable = (path: string) => (statSync(path).mode & 0o222) !== 0;
      return { commit: git(link, "rev-parse", "HEAD"), files: readdirSync(link).toSorted(), isWritable: isWritable(link) || isWritable(join(link, "built-on.txt")) };
    } finally {
      await lease.release();
    }
  };

  const seen = await dependencyInSlot();
  expect(seen).toEqual({ commit: merged.to, files: expect.arrayContaining(["built-on.txt"]), isWritable: false });
  await commitOnPlanCentral(firstStore, "later");
  await startApprovedPlan(first, "linked", {});
  const seenAfterLaterMerge = await dependencyInSlot();
  expect(seenAfterLaterMerge).toEqual(seen);
  expect(seenAfterLaterMerge.files).not.toContain("later.txt");

  await mergeAndLand(waveB.id, await commitOnPlanCentral(secondStore, "dependent"));
  expect([await isPlanLanded(firstStore), await isPlanLanded(secondStore)]).toEqual([true, true]);
  const [firstTarget, secondTarget] = [(await readPlanState(firstStore))!.landed!.target, (await readPlanState(secondStore))!.landed!.target];
  expect(factoryGit(first, "merge-base", merged.to, firstTarget)).toBe(merged.to);
  expect(git(second, "show", `${secondTarget}:dependent.txt`)).toBe("dependent");
});

test("a two-repository plan whose built-on repository fails to land moves neither target", async () => {
  const { first, second, firstStore, secondStore, waveA } = await crossRepoPlan("unlanded");
  await mergeAndLand(waveA.id, await commitOnPlanCentral(firstStore, "built-on"));
  const [waveB] = await planWaves(second, secondStore);
  const targets = async () => [git(first, "rev-parse", (await readPlanState(firstStore))!.target), git(second, "rev-parse", (await readPlanState(secondStore))!.target)];
  const targetsBefore = await targets();

  writeFileSync(join((await readPlanState(firstStore))!.worktree, "dirt.txt"), "uncommitted\n");
  await mergeAndLand(waveB.id, await commitOnPlanCentral(secondStore, "dependent"));
  expect((await readPlanState(firstStore))!.landingFailure).not.toBeNull();
  expect([await isPlanLanded(firstStore), await isPlanLanded(secondStore)]).toEqual([false, false]);
  expect(await targets()).toEqual(targetsBefore);
});

test("a plan whose waiting specification's cross-repository dependency was cancelled notes the supervisor once", async () => {
  const { first, waveA } = await crossRepoPlan("stuck");
  await appendWaveEvent(waveA.id, { kind: "stage", stage: "cancelled", reason: null });
  const stuckNotes = async () => (await readWave(waveA.id)).events.filter((event) => event.kind === "note" && event.by === "plan_failed");

  expect((await startApprovedPlan(first, "stuck", {})).waiting).toEqual(["specification-2"]);
  const notes = await stuckNotes();
  expect(notes).toHaveLength(1);
  for (const named of ["specification-2", "specification-1", first, "cancelled"]) expect(JSON.stringify(notes[0])).toContain(named);

  await startApprovedPlan(first, "stuck", {});
  expect(await stuckNotes()).toHaveLength(1);
});

test("approval notes on the later declared wave the specifications of its repository it has no builds-on path to, once", async () => {
  const cases: { name: string; links: Record<string, string[]>; noted: string[] }[] = [
    { name: "unlinked", links: { a: [], b: [] }, noted: ["specification-1", "specification-2"] },
    { name: "direct", links: { a: [], b: ["a"] }, noted: [] },
    { name: "transitive", links: { a: [], c: ["a"], b: ["c"] }, noted: [] },
  ];
  for (const { name, links, noted } of cases) {
    const repo = await approvalRepo(`unlinked-${name}`);
    const brainstorm = await openBrainstorm(repo);
    const ids: Record<string, string> = {};
    for (const [key, linked] of Object.entries(links)) {
      const item = await brainstorm.logs.specification.add(specification("p", `feat: ${key}`, { after: linked.map((dependency) => ids[dependency]) }), "user");
      ids[key] = item.id;
    }
    await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");
    const planNotes = async () => {
      const waves = await listWaves({ repo });
      return waves.flatMap(({ declaration, events }) => events.filter((event) => event.kind === "note" && event.by === "plan").map((event) => ({ tag: declaration.tag, event })));
    };

    const { declared } = await startApprovedPlan(repo, "p", {});
    const notes = await planNotes();
    const expected = noted.length === 0 ? [] : [declared.at(-1)!];
    expect(notes.map((note) => note.tag)).toEqual(expected);
    for (const id of noted) expect(JSON.stringify(notes[0].event)).toContain(id);

    expect((await startApprovedPlan(repo, "p", {})).declared).toEqual([]);
    expect(await planNotes()).toHaveLength(notes.length);
  }
});

test("brainstorm.open marks the calling session idempotently and refuses a call without a session", async () => {
  const repo = makeRepo();
  const first = (await callAction("brainstorm.open", { repo }, { cwd: repo, origin: "s1" })) as { repo: string; store: string; seqs: Record<string, number> };
  expect(findBrainstorm(repo)).not.toBeNull();
  expect(brainstormSession("s1")).toEqual({ repo, store: brainstormStore(repo), seqs: first.seqs });
  expect(Object.keys(first.seqs).toSorted()).toEqual([...BRAINSTORM_RECORDS].toSorted());
  expect(await callAction("brainstorm.open", { repo }, { cwd: repo, origin: "s1" })).toEqual(first);
  const marks = join(factoryHome(), "brainstorm-sessions");
  const marksBefore = readdirSync(marks);
  await expectError(callAction("brainstorm.open", { repo }, { cwd: repo }), "invalid");
  expect(readdirSync(marks)).toEqual(marksBefore);
});

test("brainstorm.call stores the reason on the edit's log line", async () => {
  const repo = makeRepo();
  const brainstorm = await openBrainstorm(repo);
  const decision = await brainstorm.logs.decision.add({ title: "d", text: "t" }, "user");
  await callAction("brainstorm.call", { repo, record: "decision", op: "edit", id: decision.id, based_on_seq: decision.seq, reason: "owner changed his mind", data: { text: "u" } }, { origin: "view-session" });
  const lines = readFileSync(brainstorm.logs.decision.file, "utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line) as { op: string; reason?: string });
  expect(lines.at(-1)).toMatchObject({ op: "edit", reason: "owner changed his mind" });
});

test("an interface approval gives the plan's waves the view's session; a call without a session is refused and writes nothing", async () => {
  const approveInNewPlan = async (planName: string, origin: string | undefined) => {
    const repo = await approvalRepo(planName);
    const brainstorm = await openBrainstorm(repo);
    await brainstorm.logs.specification.add(specification(planName, "feat: a"), "user");
    const plan = await brainstorm.logs.plan.add({ plan_name: planName, approved: "no" }, "user");
    return { repo, plan, approve: () => callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data: { approved: "yes" } }, { cwd: repo, origin }) };
  };
  const waveOrigin = async (repo: string, planName: string) => (await planWaves(repo, `${basename(repo)}/${planName}`))[0].origin;

  const viewSession = await approveInNewPlan("viewed", "view-session");
  await viewSession.approve();
  expect(await waveOrigin(viewSession.repo, "viewed")).toBe("view-session");

  const sessionless = await approveInNewPlan("sessionless", undefined);
  expect((await failure(sessionless.approve())).code).toBe("invalid");
  expect((await (await openBrainstorm(sessionless.repo)).logs.plan.get(sessionless.plan.id))?.approved).toBe("no");
});
