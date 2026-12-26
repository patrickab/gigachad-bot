/** The goal reads of `graph.ts` (the open plans, one goal, what surrounds a wave), over a brainstorm and plan stores written by hand in the wave fixture's home. */
import { expect } from "bun:test";
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { appendWaveEvent, wavePath } from "../wave/wave-store.ts";
import { addGoal, caseDir, commit, goalWave, useWaveFixture } from "../wave/wave-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { readGoal, readGraph, readSurroundings, revisionOf, revisionSeqs } from "./graph.ts";
import { appendPlanEvent } from "./plan-state.ts";
import { createPlanStore } from "./plan-store.ts";

const test = useWaveFixture();

async function world() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = join(caseDir, "repo");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  commit(repo, "factory.yaml", "gates: []\n", "init");
  const brainstorm = await openBrainstorm(repo);
  const { logs } = brainstorm;

  const plan = async (planName: string, fields: { approved?: "yes"; parked?: "yes" } = {}) =>
    (await logs.plan.add({ plan_name: planName, approved: "no", ...fields }, "user")).id;
  /** An approved plan whose start made its store. Its worktree is found by `planName`: unique in this file. */
  const startedPlan = async (planName: string) => {
    const store = (await createPlanStore(repo, planName, repo, undefined)).plan;
    const id = await plan(planName, { approved: "yes" });
    await logs.plan.edit(id, { factory_plans: [store] }, "factory", (await logs.plan.get(id))!.seq);
    return { id, store };
  };
  const goal = (planName: string, after: string[] = []) => addGoal(repo, planName, after);
  const goalsById = async () => Object.fromEntries((await readGraph(brainstorm)).plans.flatMap((entry) => entry.goals).map((entry) => [entry.id, entry]));
  return { repo, brainstorm, plan, startedPlan, goal, goalsById };
}

const cancel = (waveId: string) => appendWaveEvent(waveId, { kind: "stage", stage: "cancelled", reason: null });

test("drafts are open; landed, cancelled and parked plans are not, and links to goals of landed plans are left out", async () => {
  const { repo, brainstorm, plan, startedPlan, goal } = await world();
  const landed = await startedPlan("landed");
  const landedGoal = await goal("landed");
  await appendPlanEvent(landed.store, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
  await startedPlan("cancelled");
  await cancel(await goalWave(repo, "cancelled", "w1", [await goal("cancelled")]));
  await plan("parked", { parked: "yes" });
  const parkedGoal = await goal("parked");
  const draft = await plan("draft");
  const draftGoal = await goal("draft", [`${landedGoal}: done`, `${parkedGoal}: needs it`]);

  const { plans } = await readGraph(brainstorm);

  expect(plans.map((entry) => [entry.id, entry.approved])).toEqual([[draft, false]]);
  expect(plans[0]!.goals).toEqual([{ id: draftGoal, title: "feat: a goal", repo: null, wave: null, isStarted: false, links: [{ to: parkedGoal, reason: "needs it" }] }]);
});

test("a goal is started only by a wave that started and was not cancelled", async () => {
  const { repo, startedPlan, goal, goalsById } = await world();
  await startedPlan("stages");
  const [queued, running, cancelled] = [await goal("stages"), await goal("stages"), await goal("stages")];
  const queuedWave = await goalWave(repo, "stages", "queued", [queued], { isQueued: true });
  const runningWave = await goalWave(repo, "stages", "running", [running]);
  const cancelledWave = await goalWave(repo, "stages", "cancelled", [cancelled]);
  await cancel(cancelledWave);

  const goals = await goalsById();

  expect(goals[queued]).toMatchObject({ wave: { id: queuedWave, stage: "queued" }, isStarted: false });
  expect(goals[running]).toMatchObject({ wave: { id: runningWave, tag: "stages/running" }, isStarted: true });
  expect(goals[cancelled]).toMatchObject({ wave: { id: cancelledWave, stage: "cancelled" }, isStarted: false });
});

function writeContract(store: string, name: string): void {
  const path = join(process.env.MEMORY_STORE_ROOT!, store, "run/contract", `${name}.md`);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `# ${name}\n`);
}

test("the goals around a wave, their relations and contracts, across plans", async () => {
  const { repo, brainstorm, startedPlan, goal } = await world();
  const base = await startedPlan("base");
  const landedGoal = await goal("base");
  await appendPlanEvent(base.store, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
  const middle = await startedPlan("middle");
  const upstream = await goal("middle", [`${landedGoal}: its API`]);
  const own = await goal("middle", [upstream]);
  const sibling = await goal("middle");
  await startedPlan("later");
  const downstream = await goal("later", [own]);
  const furtherDownstream = await goal("later", [downstream]);
  await goal("later", [landedGoal]);
  const ownWave = await goalWave(repo, "middle", "own", [own]);
  await appendWaveEvent(ownWave, { kind: "contract", name: "api", paths: [], changes: [], done: [] });
  await appendWaveEvent(ownWave, { kind: "contract", name: "unwritten", paths: [], changes: [], done: [] });
  const fixWave = await goalWave(repo, "middle", "fix", []);
  for (const name of ["api", "wave-middle-own", "wave-middle-fix", "agreed"]) writeContract(middle.store, name);

  const { goals, wavesWithoutGoal } = await readSurroundings(brainstorm, middle.store, [own]);

  const contractNames = (contracts: { name: string }[]) => contracts.map((contract) => contract.name).sort();
  expect(Object.fromEntries(goals.map((entry) => [entry.record.id, [entry.relation, contractNames(entry.contracts)]]))).toEqual({
    [landedGoal]: ["upstream", []],
    [upstream]: ["upstream", ["agreed"]],
    [own]: ["own", ["api", "wave-middle-own"]],
    [sibling]: ["plan", ["agreed"]],
    [downstream]: ["downstream", []],
    [furtherDownstream]: ["downstream", []],
  });
  expect(wavesWithoutGoal).toMatchObject([{ id: fixWave, tag: "middle/fix", contracts: [{ store: `${basename(repo)}/middle`, name: "wave-middle-fix" }] }]);
  expect(await readGoal(brainstorm, landedGoal)).toMatchObject({
    plan: { id: base.id, status: "landed" },
    needs: [],
    neededBy: expect.arrayContaining([{ goal: upstream, reason: "its API" }]),
  });
  await expect(readGoal(brainstorm, "specification-999")).rejects.toThrow(expect.objectContaining({ code: "not_found" }));
});

test("an unreadable wave throws", async () => {
  const { repo, brainstorm, startedPlan, goal } = await world();
  await startedPlan("unreadable");
  const waveId = await goalWave(repo, "unreadable", "w1", [await goal("unreadable")]);
  const readableLog = readFileSync(wavePath(waveId), "utf8");
  const lastAction = JSON.parse(readableLog.trim().split("\n").at(-1)!) as { seq: number };
  appendFileSync(wavePath(waveId), `${JSON.stringify({ ...lastAction, seq: lastAction.seq + 1, data: { kind: "from_a_newer_release" } })}\n`);

  await expect(readGraph(brainstorm)).rejects.toThrow(waveId);
  // The fixture's cleanup reads every wave.
  writeFileSync(wavePath(waveId), readableLog);
});

test("a revision maps back to its seqs, and an unknown one is invalid", async () => {
  const { brainstorm, plan, goal } = await world();
  await plan("p");
  await goal("p");

  const { revision } = await readGraph(brainstorm);

  const seqs = { specification: await brainstorm.logs.specification.lastSeq(), plan: await brainstorm.logs.plan.lastSeq() };
  expect(revisionSeqs(revision)).toEqual(seqs);
  expect(revisionOf(seqs)).toBe(revision);
  expect(() => revisionSeqs("yesterday")).toThrow(expect.objectContaining({ code: "invalid" }));
});
