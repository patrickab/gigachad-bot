/**
 * The approval of a plan as its run facts show it: each plan store it creates records its spec inputs once; a
 * cross-repository dependency's merged commit is the dependent wave's fixed dependency, its plan's central branch is pushed to
 * its upstream, again after a refused push, and both are named in the dependent's goal; a later wave of that store gets the
 * store's dependencies.
 * Its start: a wave for every goal at once, once whatever calls race, and completed after it was cut off.
 * Whose it is: the session that recorded it, the approving one once that is gone.
 * What a started plan refuses: its deletion while it is built, moving a specification that has a wave, and edits of one
 * whose wave takes no new goal, except of its links until the plan landed.
 * Uses the wave fixture (`wave-test-kit.ts`) for a home with a faked `pi`.
 */
import { afterEach, beforeEach, expect, mock, spyOn } from "bun:test";
import { existsSync, mkdirSync, renameSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { EngineError, type Engine } from "harness-bridge";
import * as engineModule from "../base/engine.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { machineName, readRunFacts, recordRunFact } from "../base/run-facts.ts";
import { proofsOfCommit } from "../central-worktree/proof.ts";
import { callAction } from "../core.ts";
import { git } from "../base/base-test-kit.ts";
import { declareWave } from "../wave/wave-declare.ts";
import * as waveStore from "../wave/wave-store.ts";
import { waveUpstreams } from "../wave/wave-links.ts";
import { appendWaveEvent, createWave, listWaves, waveLogPath } from "../wave/wave-store.ts";
import { beforePlanRecordsLock, caseDir, commit, declaration, editGoal, useWaveFixture } from "../wave/wave-test-kit.ts";
import * as toolServerModule from "../agents/tool-server.ts";
import { openBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { performUserCall, startApprovedPlan, stopPlan } from "./plan-approval.ts";
import { appendPlanEvent, readPlanState } from "./plan-state.ts";
import * as architectModule from "./architect.ts";
import { supervisorOf } from "./plan-supervisors.ts";
import { createPlanStore, landingLockPath, specificationMarkdown, WAVE_PLAN_STEPS } from "./plan-store.ts";
import { PLAN_COMMIT } from "../task/core-test-kit.ts";
import { FACTORY_YAML, recordPlanStores, registeredRepoOnMain, repoOnMain } from "./plan-test-kit.ts";

const test = useWaveFixture();

// The approval declares its waves and looks at them again without their runners: each would start an orchestrator that
// only the test of a missing runner looks at.
beforeEach(() => {
  spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  spyOn(waveStore, "pokeWaveRunner").mockResolvedValue();
});
afterEach(() => mock.restore());

const HEADED_SOURCE = "/** Says hello. */\nexport const hello = 1;\n";
const BARE_SOURCE = "export const bare = 2;\n";

/** A registered repository `name` with its brainstorm. */
async function plannedRepo(name: string): Promise<{ repo: string; brainstorm: Brainstorm }> {
  const repo = await registeredRepoOnMain(name);
  return { repo, brainstorm: await openBrainstorm(repo) };
}

/** An approved plan `planName` of one specification linked to the goals `after`; answers its record id. */
async function approvedPlan({ logs }: Brainstorm, planName: string, after: string[] = []): Promise<string> {
  await logs.specification.add({ plan_name: planName, title: "feat: a", today: [], requirements: ["REQ a"], constraints: [], after }, "user");
  return (await logs.plan.add({ plan_name: planName, approved: "yes", ...PLAN_COMMIT }, "user")).id;
}

const waveTags = async (repo: string) => (await listWaves({ repo })).map((wave) => wave.declaration.tag);

test("approval declares every goal's wave at once, those with links queued, but one whose upstream lies unmerged in another repository", async () => {
  const { repo, brainstorm } = await plannedRepo("at-once");
  const other = (await plannedRepo("at-once-other")).repo;
  const { specification, plan } = brainstorm.logs;
  const goal = async (planName: string, after: string[], goalRepo = "") =>
    (await specification.add({ plan_name: planName, title: "feat: a", requirements: ["REQ"], after, repo: goalRepo }, "user")).id;
  const elsewhere = await goal("later", []);
  const free = await goal("p", []);
  const behindFree = await goal("p", [free]);
  const behindPlanWithoutWave = await goal("p", [elsewhere]);
  const inOther = await goal("p", [], other);
  const behindOther = await goal("p", [`${inOther}: its API`]);
  await plan.add({ plan_name: "p", approved: "yes" }, "user");

  const start = await startApprovedPlan(repo, "p", {});

  expect(start).toEqual({ declared: [free, behindFree, behindPlanWithoutWave, inOther].map((id) => `p/${id}`), updated: [], waiting: [behindOther] });
  const stages = (await listWaves({})).map(({ fold }) => [fold.specifications![0], fold.stage, fold.after]);
  expect(Object.fromEntries(stages.map(([id, stage]) => [id, stage]))).toEqual({ [free]: "orchestrating", [behindFree]: "queued", [behindPlanWithoutWave]: "queued", [inOther]: "orchestrating" });
  expect(stages.flatMap(([, , after]) => after)).toEqual([]);
}, 30_000);

test("the wave declared for a specification holds the reads of the architect's done turn, one without any has none", async () => {
  const { repo, brainstorm } = await plannedRepo("architect-reads");
  const goal = async () => (await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: a", requirements: ["REQ"] }, "user")).id;
  const read = await goal();
  const unread = await goal();
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes", architect: "yes" }, "user");
  spyOn(architectModule, "startArchitect").mockResolvedValue(true);
  await startApprovedPlan(repo, "p", {});
  const [store] = (await brainstorm.logs.plan.state())[0]!.factory_plans as string[];
  const reads = [{ path: "src/" }, { path: "factory.yaml", full: true }];
  const specifications = [
    { specification: read, provides: [], consumes: [], reads },
    { specification: unread, provides: [], consumes: [] },
  ];
  await architectModule.appendArchitectEvent(store!, { kind: "turn", id: "turn-1", origin: null });
  await architectModule.appendArchitectEvent(store!, { kind: "end", id: "turn-1", state: "done", decisions: [], specifications });

  await startApprovedPlan(repo, "p", {});

  const declared = (await listWaves({ repo })).map(({ declaration }) => [declaration.specifications![0], declaration.reads]);
  expect(Object.fromEntries(declared)).toEqual({ [read]: reads, [unread]: undefined });
}, 30_000);

test("a wave started on the commit another plan landed starts no gate proof", async () => {
  const { repo, brainstorm } = await plannedRepo("landed-tip");
  await approvedPlan(brainstorm, "first");
  await approvedPlan(brainstorm, "second");
  await startApprovedPlan(repo, "first", {});
  const [firstWave] = await listWaves({ repo });
  commit(repo, "factory.yaml", 'merge_gates: [["true"]]\n', "feat: first");
  const landed = git(repo, "rev-parse", "main");
  await appendWaveEvent(firstWave.declaration.id, { kind: "merge", from: "base", to: "a-commit-of-the-central-branch" });
  await appendWaveEvent(firstWave.declaration.id, { kind: "stage", stage: "merged", reason: null });
  await appendPlanEvent(`${basename(repo)}/first`, { kind: "landed", target: "main", commit: landed });

  await startApprovedPlan(repo, "second", {});
  const secondWave = (await listWaves({ repo })).at(-1)!;
  expect([secondWave.declaration.tag, secondWave.declaration.base]).toEqual(["second/specification-2", landed]);
  expect(await proofsOfCommit(repo, landed)).toHaveLength(0);
}, 30_000);

test("waves.start by hand is refused behind an unmerged goal of another repository, and takes its commit once merged", async () => {
  const { repo, brainstorm } = await plannedRepo("by-hand");
  const other = (await plannedRepo("by-hand-other")).repo;
  const { specification, plan } = brainstorm.logs;
  const goal = async (after: string[], goalRepo = "") =>
    (await specification.add({ plan_name: "p", title: "feat: a", requirements: ["REQ"], after, repo: goalRepo }, "user")).id;
  const elsewhere = await goal([], other);
  const behind = await goal([elsewhere]);
  await plan.add({ plan_name: "p", approved: "yes" }, "user");
  await startApprovedPlan(repo, "p", {});
  const params = { repo, tag: "by-hand", title: "feat: a", plan: `${basename(repo)}/p`, goal: "Build it.", specifications: [behind] };
  const start = () => callAction("waves.start", params, { cwd: repo });

  await expect(start()).rejects.toMatchObject({ code: "refused" });

  const [upstreamWave] = await listWaves({ repo: other });
  const merged = git(other, "rev-parse", "p");
  await appendWaveEvent(upstreamWave!.declaration.id, { kind: "merge", from: "f".repeat(40), to: merged });
  await appendWaveEvent(upstreamWave!.declaration.id, { kind: "stage", stage: "merged", reason: null });
  await start();
  const [byHand] = await listWaves({ repo });
  expect(byHand!.declaration.dependencies).toEqual([{ repo: other, commit: merged }]);
}, 30_000);

test("a goal behind another repository only through a goal of its own waits like it and gets the same dependency", async () => {
  const { repo, brainstorm } = await plannedRepo("chain");
  const other = (await plannedRepo("chain-other")).repo;
  const { specification, plan } = brainstorm.logs;
  const goal = async (planName: string, after: string[], goalRepo = "") =>
    (await specification.add({ plan_name: planName, title: "feat: a", requirements: ["REQ"], after, repo: goalRepo }, "user")).id;
  const elsewhere = await goal("p", [], other);
  const middle = await goal("p", [elsewhere]);
  const last = await goal("p", [middle]);
  const lastOfOtherPlan = await goal("q", [middle]);
  for (const planName of ["p", "q"]) await plan.add({ plan_name: planName, approved: "yes" }, "user");

  expect(await startApprovedPlan(repo, "p", {})).toMatchObject({ declared: [`p/${elsewhere}`], waiting: [middle, last] });
  expect(await startApprovedPlan(repo, "q", {})).toMatchObject({ declared: [], waiting: [lastOfOtherPlan] });

  const [upstreamWave] = await listWaves({ repo: other });
  const merged = git(other, "rev-parse", "p");
  await appendWaveEvent(upstreamWave!.declaration.id, { kind: "merge", from: "f".repeat(40), to: merged });
  await appendWaveEvent(upstreamWave!.declaration.id, { kind: "stage", stage: "merged", reason: null });
  // Before its upstream `middle` has a wave, then after: the dependency comes from the merge, then from that wave.
  expect((await startApprovedPlan(repo, "q", {})).declared).toEqual([`q/${lastOfOtherPlan}`]);
  expect((await startApprovedPlan(repo, "p", {})).declared).toEqual([`p/${middle}`, `p/${last}`]);
  const later = await goal("r", [middle]);
  await plan.add({ plan_name: "r", approved: "yes" }, "user");
  expect((await startApprovedPlan(repo, "r", {})).declared).toEqual([`r/${later}`]);

  const dependencies = (await listWaves({ repo })).map(({ declaration }) => declaration.dependencies);
  expect(dependencies).toEqual(Array(4).fill([{ repo: other, commit: merged }]));
}, 30_000);

test("a goal that left the plan after the start was claimed gets no wave in it, the plan's other goals get theirs", async () => {
  const { repo, brainstorm } = await plannedRepo("left");
  const { specification, plan } = brainstorm.logs;
  const goal = async (title: string) => (await specification.add({ plan_name: "p", title, requirements: ["REQ"], after: [] }, "user")).id;
  const [first, moved, last] = [await goal("feat: a"), await goal("feat: b"), await goal("feat: c")];
  await plan.add({ plan_name: "p", approved: "yes" }, "user");
  // The branch of the goal's wave is there: its declaration is all but recorded.
  const isDeclaring = () => git(repo, "branch", "--list", `p-p-${moved}`) !== "";
  let isMoved = false;
  const asked = beforePlanRecordsLock(async () => {
    if (isMoved || !isDeclaring()) return;
    isMoved = true;
    await editGoal(repo, moved, { plan_name: "q" });
  });

  const start = await startApprovedPlan(repo, "p", {}).finally(asked.restore);

  expect(isMoved).toBe(true);
  expect(start.declared).toEqual([`p/${first}`, `p/${last}`]);
  expect((await waveTags(repo)).toSorted()).toEqual([`p/${first}`, `p/${last}`]);
  expect(isDeclaring()).toBe(false);
}, 30_000);

test("two starts at once make one set of waves", async () => {
  const { repo, brainstorm } = await plannedRepo("raced");
  await approvedPlan(brainstorm, "p");
  const starts = await Promise.all([startApprovedPlan(repo, "p", {}), startApprovedPlan(repo, "p", {})]);
  expect(starts.flatMap((start) => start.declared)).toEqual(["p/specification-1"]);
  expect(await waveTags(repo)).toEqual(["p/specification-1"]);
}, 30_000);

test("a specification an existing wave was given by waves.update gets no wave of its own, and that wave keeps its goal", async () => {
  const { repo, brainstorm } = await plannedRepo("given");
  await approvedPlan(brainstorm, "p");
  await startApprovedPlan(repo, "p", {});
  const [wave] = await listWaves({ repo });
  const { id: given } = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
  await callAction("waves.update", { id: wave.declaration.id, specifications: [...wave.fold.specifications!, given] });

  expect(await startApprovedPlan(repo, "p", {})).toEqual({ declared: [], updated: [], waiting: [] });
  const waves = await listWaves({ repo });
  expect(waves.map(({ fold }) => fold.goal)).toEqual([wave.fold.goal]);
}, 30_000);

test("a specification moved off its cancelled wave lets the ones building on it start behind the wave that serves it now", async () => {
  const { repo, brainstorm } = await plannedRepo("rehomed");
  await approvedPlan(brainstorm, "p");
  const { id: moved } = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
  await startApprovedPlan(repo, "p", {});
  const [serving, own] = await listWaves({ repo });
  await appendWaveEvent(own.declaration.id, { kind: "stage", stage: "cancelled", reason: null });
  await callAction("waves.update", { id: serving.declaration.id, specifications: [...serving.fold.specifications!, moved] });
  const after = serving.fold.specifications!.concat(moved);
  await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: c", today: [], requirements: ["REQ c"], constraints: [], after }, "user");

  expect((await startApprovedPlan(repo, "p", {})).declared).toEqual(["p/specification-3"]);
  const upstreams = await waveUpstreams((await listWaves({ repo })).at(-1)!.fold);
  expect(upstreams.map(({ wave }) => wave?.id)).toEqual([serving.declaration.id, serving.declaration.id]);
}, 30_000);

const USER_CONTEXT = { origin: "user-session" };

test("renaming a plan that has not started moves its specifications with it; a started plan keeps its name", async () => {
  const { repo, brainstorm } = await plannedRepo("renamed");
  const firstId = await approvedPlan(brainstorm, "first");
  const { id: secondId } = await brainstorm.logs.plan.add({ plan_name: "second", approved: "no" }, "user");
  await brainstorm.logs.specification.add({ plan_name: "second", title: "feat: a", today: [], requirements: ["REQ a"], constraints: [] }, "user");
  await brainstorm.logs.specification.add({ plan_name: "second", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
  await startApprovedPlan(repo, "first", {});
  const rename = async (id: string, planName: string) => {
    const { seq } = (await brainstorm.logs.plan.get(id))!;
    return performUserCall(brainstorm, "plan", { op: "edit", id, based_on_seq: seq, data: { plan_name: planName } }, USER_CONTEXT);
  };
  const specificationNames = async () => (await brainstorm.logs.specification.state()).map((specification) => specification.plan_name);

  expect(await rename(secondId, "later")).toMatchObject({ item: { plan_name: "later" }, started: { declared: [] } });
  expect(await specificationNames()).toEqual(["first", "later", "later"]);

  const namesake = await brainstorm.logs.plan.add({ plan_name: "first", approved: "no" }, "user");
  await rename(namesake.id, "spare");
  expect(await specificationNames()).toEqual(["first", "later", "later"]);

  const started = await brainstorm.logs.plan.get(firstId);
  await expect(rename(firstId, "other")).rejects.toMatchObject({ code: "refused" });
  expect(await brainstorm.logs.plan.get(firstId)).toEqual(started);
  expect(await specificationNames()).toEqual(["first", "later", "later"]);
}, 30_000);

test("another session parks a plan, and changes nothing else of it", async () => {
  const { brainstorm } = await plannedRepo("cleared");
  const { id, seq } = await brainstorm.logs.plan.add({ plan_name: "p", approved: "no" }, "user");
  const owned = await brainstorm.logs.plan.edit(id, { sessions: ["other-session"] }, "user", seq);
  const edit = (data: Record<string, unknown>) => performUserCall(brainstorm, "plan", { op: "edit", id, based_on_seq: owned.seq, data }, USER_CONTEXT);

  await expect(edit({ parked: "yes", priority: 1 })).rejects.toMatchObject({ code: "refused" });
  expect(await edit({ parked: "yes" })).toMatchObject({ item: { parked: "yes", sessions: ["other-session"] } });
});

test("a running, stuck or waiting plan is not deleted; a landed, a cancelled and a never started one is", async () => {
  const { repo, brainstorm } = await plannedRepo("deleted");
  const purge = (id: string) => performUserCall(brainstorm, "plan", { op: "purge", id }, USER_CONTEXT);
  const planIds = async () => (await brainstorm.logs.plan.state()).map((plan) => plan.id);
  const landing = await approvedPlan(brainstorm, "landing");
  const cancelled = await approvedPlan(brainstorm, "cancelled");
  const unstarted = await approvedPlan(brainstorm, "unstarted");
  for (const planName of ["landing", "cancelled"]) await startApprovedPlan(repo, planName, {});
  const store = `${basename(repo)}/landing`;

  await expect(purge(landing)).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("running") });
  const [wave] = await listWaves({ plan: store });
  await appendWaveEvent(wave.declaration.id, { kind: "stage", stage: "merged", reason: null });
  await appendPlanEvent(store, { kind: "landing_failed", reason: "its checks failed" });
  await expect(purge(landing)).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("stuck") });
  expect(await planIds()).toEqual([landing, cancelled, unstarted]);

  await appendPlanEvent(store, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
  const [cancelledWave] = await listWaves({ plan: `${basename(repo)}/cancelled` });
  await appendWaveEvent(cancelledWave.declaration.id, { kind: "stage", stage: "cancelled", reason: null });
  for (const id of [unstarted, landing, cancelled]) await purge(id);
  expect(await planIds()).toEqual([]);
}, 30_000);

test("a stopped plan is a draft that keeps its merged work, and its next approval builds only the rest", async () => {
  const { repo, brainstorm } = await plannedRepo("stopped");
  const { logs } = brainstorm;
  const id = await approvedPlan(brainstorm, "p");
  await logs.specification.add({ plan_name: "p", title: "feat: b", requirements: ["REQ b"] }, "user");
  await startApprovedPlan(repo, "p", {});
  const store = `${basename(repo)}/p`;
  const [merged, open] = await listWaves({ plan: store });
  await appendWaveEvent(merged.declaration.id, { kind: "stage", stage: "merged", reason: null });

  expect(await stopPlan(brainstorm, id, undefined)).toEqual({ cancelled: [open.declaration.tag] });
  const stopped = (await logs.plan.get(id))!;
  expect(stopped).toMatchObject({ approved: "no", factory_plans: [], stopped_plans: [store] });
  expect(await startApprovedPlan(repo, "p", {})).toEqual({ declared: [], updated: [], waiting: [] });
  await expect(callAction("plans.finish", { plan: store }, { cwd: repo })).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("stopped") });
  await expect(stopPlan(brainstorm, id, undefined)).rejects.toMatchObject({ code: "refused" });

  const { started } = await performUserCall(brainstorm, "plan", { op: "edit", id, based_on_seq: stopped.seq, data: { approved: "yes" } }, USER_CONTEXT);
  expect(started!.declared).toEqual([open.declaration.tag]);
  expect(await logs.plan.get(id)).toMatchObject({ approved: "yes", factory_plans: [store], stopped_plans: [] });
  expect((await listWaves({ plan: store })).map((wave) => wave.fold.stage)).toEqual(["merged", "cancelled", "orchestrating"]);
}, 30_000);

test("a stopped plan is deleted by any session, with its goals but those another plan links to", async () => {
  const { repo, brainstorm } = await plannedRepo("removed");
  const { logs } = brainstorm;
  const id = await approvedPlan(brainstorm, "p");
  await logs.specification.add({ plan_name: "p", title: "feat: b", requirements: ["REQ b"] }, "user");
  await logs.specification.add({ plan_name: "q", title: "feat: c", requirements: ["REQ c"], after: ["specification-2"] }, "user");
  const { seq } = (await logs.plan.get(id))!;
  await logs.plan.edit(id, { sessions: ["other-session"] }, "user", seq);
  await startApprovedPlan(repo, "p", {});
  await stopPlan(brainstorm, id, undefined);

  await performUserCall(brainstorm, "plan", { op: "purge", id }, USER_CONTEXT);
  expect(await logs.plan.state()).toEqual([]);
  expect((await logs.specification.state()).map((goal) => goal.id)).toEqual(["specification-2", "specification-3"]);
}, 30_000);

test("a plan that is landing is not stopped", async () => {
  const { repo, brainstorm } = await plannedRepo("landing-now");
  const id = await approvedPlan(brainstorm, "p");
  await startApprovedPlan(repo, "p", {});
  const landingLock = landingLockPath(`${basename(repo)}/p`);
  await lockFile(landingLock, "landing");
  await expect(stopPlan(brainstorm, id, undefined)).rejects.toThrow("landing right now");
  await unlockFile(landingLock);
  expect(await brainstorm.logs.plan.get(id)).toMatchObject({ approved: "yes" });
}, 30_000);

test("a started plan that waits for another's wave is not deleted", async () => {
  const { repo, brainstorm } = await plannedRepo("waits");
  await approvedPlan(brainstorm, "first");
  const waiting = await approvedPlan(brainstorm, "second", ["specification-1"]);
  for (const planName of ["first", "second"]) await startApprovedPlan(repo, planName, {});

  await expect(performUserCall(brainstorm, "plan", { op: "purge", id: waiting }, USER_CONTEXT)).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("waiting") });
  expect(await brainstorm.logs.plan.get(waiting)).toBeDefined();
}, 30_000);

test("a specification with a wave keeps its plan name and takes other edits; one without a wave moves", async () => {
  const { repo, brainstorm } = await plannedRepo("kept");
  await approvedPlan(brainstorm, "p");
  await startApprovedPlan(repo, "p", {});
  const [served] = await brainstorm.logs.specification.state();
  const edit = (id: string, seq: number, data: Record<string, unknown>) => performUserCall(brainstorm, "specification", { op: "edit", id, based_on_seq: seq, data }, USER_CONTEXT);

  await expect(edit(served.id, served.seq, { plan_name: "other" })).rejects.toMatchObject({ code: "refused" });
  expect(await brainstorm.logs.specification.get(served.id)).toEqual(served);
  expect((await edit(served.id, served.seq, { plan_name: "p", title: "feat: retitled" })).item!.title).toBe("feat: retitled");

  const waveless = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
  expect((await edit(waveless.id, waveless.seq, { plan_name: "other" })).item!.plan_name).toBe("other");
}, 30_000);

test("links of a goal whose wave is reviewing or merged can be edited until its plan landed, its other fields cannot", async () => {
  const { repo, brainstorm } = await plannedRepo("linked");
  await approvedPlan(brainstorm, "p");
  await startApprovedPlan(repo, "p", {});
  const { id: upstream } = await brainstorm.logs.specification.add({ plan_name: "other", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
  const [wave] = await listWaves({ repo });
  const goal = async () => (await brainstorm.logs.specification.get("specification-1"))!;
  const edit = async (data: Record<string, unknown>) => {
    const { id, seq } = await goal();
    return performUserCall(brainstorm, "specification", { op: "edit", id, based_on_seq: seq, data }, USER_CONTEXT);
  };

  for (const stage of ["reviewing", "merged"] as const) {
    await appendWaveEvent(wave.declaration.id, { kind: "stage", stage, reason: null });
    expect((await edit({ after: [upstream] })).item!.after).toEqual([upstream]);
    expect((await edit({ after: [] })).item!.after).toEqual([]);
    await expect(edit({ title: "feat: retitled" })).rejects.toMatchObject({ code: "refused" });
    await expect(edit({ after: [upstream], title: "feat: retitled" })).rejects.toMatchObject({ code: "refused" });
  }

  await appendPlanEvent(`${basename(repo)}/p`, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
  const landed = await goal();
  for (const data of [{ after: [upstream] }, { title: "feat: retitled" }]) await expect(edit(data)).rejects.toMatchObject({ code: "refused" });
  expect(await goal()).toEqual(landed);
}, 30_000);

/** What a start of the plan `p` left when it was cut off after its record was marked as started. */
const CUT_OFF_CASES: { name: string; leave: (repo: string) => Promise<void> | void }[] = [
  { name: "marked", leave: () => undefined },
  { name: "worktree", leave: (repo) => void git(repo, "worktree", "add", "--quiet", "-b", "p", join(caseDir, "leftover"), "main") },
  { name: "store", leave: (repo) => void mkdirSync(join(memoryStoreRoot(), basename(repo), "p", "run"), { recursive: true }) },
  {
    name: "wave-branch",
    leave: async (repo) => {
      await createPlanStore(repo, "p", repo, undefined);
      git(repo, "branch", "p-p-specification-1", "p");
    },
  },
];

for (const { name, leave } of CUT_OFF_CASES) test(`a start cut off after the record was marked (${name}) is completed by the next call`, async () => {
  const { repo, brainstorm } = await plannedRepo(`cut-${name}`);
  const store = `${basename(repo)}/p`;
  await recordPlanStores(repo, await approvedPlan(brainstorm, "p"), store);
  await leave(repo);

  expect((await startApprovedPlan(repo, "p", {})).declared).toEqual(["p/specification-1"]);
  const { worktree } = (await readPlanState(store))!;
  expect(git(worktree, "rev-parse", "--abbrev-ref", "HEAD")).toBe("p");
  expect((await startApprovedPlan(repo, "p", {})).declared).toEqual([]);
  expect(await waveTags(repo)).toEqual(["p/specification-1"]);
}, 30_000);

test("a wave whose declaration was cut off before its runner started gets one by the next call", async () => {
  mock.restore();
  const { repo, brainstorm } = await plannedRepo("runnerless");
  const store = `${basename(repo)}/p`;
  await recordPlanStores(repo, await approvedPlan(brainstorm, "p"), store);
  await createPlanStore(repo, "p", repo, undefined);
  const [specification] = await brainstorm.logs.specification.state();
  const waveId = crypto.randomUUID();
  const branch = "p-p-specification-1";
  git(repo, "branch", branch, "p");
  // The specification's own title and goal: a changed goal would start the runner too.
  const goal = specificationMarkdown({ ...specification, repo });
  await createWave(declaration(waveId, { repo, plan: store, tag: "p/specification-1", title: specification.title, goal, specifications: [specification.id], branch, target: "p", base: git(repo, "rev-parse", "p") }));
  expect(existsSync(waveLogPath(waveId))).toBe(false);

  expect(await startApprovedPlan(repo, "p", {})).toEqual({ declared: [], updated: [], waiting: [] });
  // A runner's output file is there from its start, however soon the runner ends.
  expect(existsSync(waveLogPath(waveId))).toBe(true);
}, 30_000);

test("a plan whose branch name is taken is refused before it is marked as started, and the branch stays", async () => {
  const { repo, brainstorm } = await plannedRepo("taken");
  const planId = await approvedPlan(brainstorm, "p");
  git(repo, "branch", "p");
  await expect(startApprovedPlan(repo, "p", {})).rejects.toMatchObject({ code: "refused" });
  expect((await brainstorm.logs.plan.get(planId))!.factory_plans).toEqual([]);
  expect(git(repo, "branch", "--list", "p")).toContain("p");
}, 30_000);

const PUSH_CASES = [
  { planName: "pushes", config: FACTORY_YAML, isPushed: true },
  { planName: "nopush", config: `${FACTORY_YAML}push: false\n`, isPushed: false },
];

/**
 * A started plan `planName` whose specification in `dependentRepo` builds on one in `dependencyRepo` (factory.yaml
 * `config`), merged at `mergedCommit`; the dependent's wave is not declared yet.
 */
async function mergedCrossRepoDependency(planName: string, config: string) {
  const dependencyRepo = repoOnMain(`${planName}-dependency`, config);
  const remote = join(caseDir, `${planName}-remote.git`);
  git(caseDir, "init", "--quiet", "--bare", "-b", "main", remote);
  git(dependencyRepo, "remote", "add", "origin", remote);
  git(dependencyRepo, "push", "--quiet", "--set-upstream", "origin", "main");
  await callAction("repos.add", {}, { cwd: dependencyRepo });
  const dependentRepo = await registeredRepoOnMain(`${planName}-dependent`);
  const brainstorm = await openBrainstorm(dependencyRepo);
  const dependency = await brainstorm.logs.specification.add({ plan_name: planName, title: "feat: a", today: [], requirements: ["REQ a"], constraints: [] }, "user");
  await brainstorm.logs.specification.add({ plan_name: planName, title: "feat: b", today: [], requirements: ["REQ b"], constraints: [], after: [dependency.id], repo: dependentRepo }, "user");
  await brainstorm.logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
  await startApprovedPlan(dependencyRepo, planName, {});
  const plan = (await readPlanState(`${basename(dependencyRepo)}/${planName}`))!;
  const mergedCommit = commit(plan.worktree, "a.txt", "a\n", "feat: a");
  const [dependencyWave] = await listWaves({ repo: dependencyRepo });
  await appendWaveEvent(dependencyWave.declaration.id, { kind: "merge", from: "f".repeat(40), to: mergedCommit });
  await appendWaveEvent(dependencyWave.declaration.id, { kind: "stage", stage: "merged", reason: null });
  return { dependencyRepo, dependentRepo, remote, plan, mergedCommit };
}

/** The commit of `branch` in the bare repository `remote`, empty when it has none. */
const remoteCommit = (remote: string, branch: string) => git(remote, "for-each-ref", "--format=%(objectname)", `refs/heads/${branch}`);

for (const { planName, config, isPushed } of PUSH_CASES) test(`a cross-repository dependency, plan ${planName}, is the dependent wave's dependency at its merged commit, pushed unless push: false; the dependent's goal and later waves follow`, async () => {
  const { dependencyRepo, dependentRepo, remote, plan, mergedCommit } = await mergedCrossRepoDependency(planName, config);

  await startApprovedPlan(dependencyRepo, planName, {});
  expect((await startApprovedPlan(dependencyRepo, planName, {})).updated).toEqual([]);

  expect(remoteCommit(remote, plan.branch)).toBe(isPushed ? mergedCommit : "");
  const [dependentWave] = await listWaves({ repo: dependentRepo });
  expect(dependentWave.fold.goal).toContain(isPushed ? `origin/${plan.branch} at ${mergedCommit}` : "push: false");
  expect(dependentWave.fold.goal).toContain(`.deps/${basename(dependencyRepo)}`);
  const expectedDependencies = [{ repo: dependencyRepo, commit: mergedCommit }];
  expect(dependentWave.declaration.dependencies).toEqual(expectedDependencies);

  const dependentStore = `${basename(dependentRepo)}/${planName}`;
  const fix = await declareWave({ repo: dependentRepo, tag: "fix", title: "fix: b", plan: dependentStore, goal: "Fix b." }, { cwd: undefined, env: undefined, origin: undefined }, WAVE_PLAN_STEPS);
  const [fixWave] = await listWaves({ ids: [fix.wave.id] });
  expect(fixWave.declaration.dependencies).toEqual(expectedDependencies);
}, 30_000);

test("after a refused push the next approval run pushes the branch and the dependent wave's goal names the pushed ref", async () => {
  const { dependencyRepo, dependentRepo, remote, plan, mergedCommit } = await mergedCrossRepoDependency("refused", FACTORY_YAML);
  const offlineRemote = `${remote}.offline`;
  const pushedRef = `origin/${plan.branch} at ${mergedCommit}`;

  renameSync(remote, offlineRemote);
  await startApprovedPlan(dependencyRepo, "refused", {});
  const [declaredWave] = await listWaves({ repo: dependentRepo });
  expect(declaredWave.fold.goal).not.toContain(pushedRef);

  renameSync(offlineRemote, remote);
  await startApprovedPlan(dependencyRepo, "refused", {});
  expect(remoteCommit(remote, plan.branch)).toBe(mergedCommit);
  const [updatedWave] = await listWaves({ repo: dependentRepo });
  expect(updatedWave.fold.goal).toContain(pushedRef);
}, 30_000);

test("approving a plan records one spec_inputs fact per plan store, with its specifications, the repository's size and map, and the machine it was written on", async () => {
  const { repo, brainstorm } = await plannedRepo("inputs");
  writeFileSync(join(repo, "binary.dat"), Buffer.from([1, 0, 2]));
  writeFileSync(join(repo, "headed.ts"), HEADED_SOURCE);
  commit(repo, "bare.ts", BARE_SOURCE, "feat: sources");
  const estimated = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: a", today: [], requirements: ["REQ a1", "REQ a2"], constraints: [], estimate: "two days" }, "user");
  const unestimated = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", today: ["today"], requirements: ["REQ b"], constraints: [] }, "user");
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");

  await startApprovedPlan(repo, "p", {});
  await startApprovedPlan(repo, "p", {});

  const store = `${basename(repo)}/p`;
  const [wave] = await listWaves({ repo });
  // The wave's own fact names its plan, which a wave-scoped read follows to the plan's spec inputs.
  await recordRunFact({ fact: "wave", at: new Date().toISOString(), wave: wave.declaration.id, plan: store, repo, base: "main" });
  const { specInputs } = await readRunFacts({ wave: wave.declaration.id });
  const textChars = (item: typeof estimated) => specificationMarkdown({ ...item, repo }).length;
  expect(specInputs.map(({ at: _at, ...inputs }) => inputs)).toEqual([
    {
      plan: store,
      machine: machineName(),
      repo: {
        sourceFiles: 3,
        sourceChars: FACTORY_YAML.length + HEADED_SOURCE.length + BARE_SOURCE.length,
        // repo-map's module tree holds every tracked file: factory.yaml, bare.ts and binary.dat have no note
        map: { unexplored: 3, stale: 0, check: 0, current: 1 },
      },
      specifications: [
        { id: estimated.id, requirements: 2, textChars: textChars(estimated), estimate: "two days" },
        { id: unestimated.id, requirements: 1, textChars: textChars(unestimated), estimate: null },
      ],
    },
  ]);
}, 30_000);

/** An approved plan `p` with an architect as `architect` says, recorded by the session `author`. */
async function authoredPlan(name: string, author: string, architect: "yes" | "no" = "no"): Promise<{ repo: string; brainstorm: Brainstorm; store: string }> {
  const { repo } = await plannedRepo(name);
  const brainstorm = await openBrainstorm(repo, author);
  await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: a", requirements: ["REQ a"] }, "user");
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes", architect }, "user");
  return { repo, brainstorm, store: `${basename(repo)}/p` };
}

/** An engine that knows every session but those in `gone`. */
function engineWithout(...gone: string[]): void {
  const getSession = async (id: string) => {
    if (gone.includes(id)) throw new EngineError("not_found", `no session ${id}`);
    return { id };
  };
  spyOn(engineModule, "connectEngine").mockResolvedValue({ getSession } as unknown as Engine);
}

const originsOf = async (repo: string, store: string) => [(await readPlanState(store))?.origin, ...(await listWaves({ repo })).map(({ fold }) => fold.origin)];

test("a plan another session approves belongs to the session that recorded it", async () => {
  const { repo, store } = await authoredPlan("authored", "author");
  engineWithout();
  await startApprovedPlan(repo, "p", { origin: "approver" });
  expect(await originsOf(repo, store)).toEqual(["author", "author"]);
}, 30_000);

test("the architect of a plan another session approves reports to the session that recorded it", async () => {
  const { repo, store } = await authoredPlan("authored-architect", "author", "yes");
  engineWithout();
  const start = spyOn(architectModule, "startArchitect").mockResolvedValue(true);
  await startApprovedPlan(repo, "p", { origin: "approver" });
  expect(start.mock.calls).toEqual([[store, "author"]]);
}, 30_000);

test("a plan whose author's session is gone belongs to the approving session, for its notices and its questions alike", async () => {
  const { repo, brainstorm, store } = await authoredPlan("orphaned", "author");
  engineWithout("author");
  await startApprovedPlan(repo, "p", { origin: "approver" });
  expect(await originsOf(repo, store)).toEqual(["approver", "approver"]);
  const [plan] = await brainstorm.logs.plan.state();
  expect(supervisorOf(plan)).toBe("approver");
}, 30_000);

test("new waves follow the plan record, whose first session also gets the questions, not the session of the store", async () => {
  const { repo, brainstorm, store } = await authoredPlan("running", "author");
  engineWithout();
  await startApprovedPlan(repo, "p", { origin: "approver" });
  const [plan] = await brainstorm.logs.plan.state();
  await brainstorm.logs.plan.edit(plan.id, { sessions: ["another", "author"] }, "factory", plan.seq);
  await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", requirements: ["REQ b"] }, "user");
  await startApprovedPlan(repo, "p", { origin: "approver" });
  const [, ...waveOrigins] = await originsOf(repo, store);
  expect(waveOrigins.sort()).toEqual(["another", "author"]);
}, 30_000);

test("an engine that fails after a takeover gives no new wave back to the deleted session", async () => {
  const { repo, brainstorm, store } = await authoredPlan("taken-over-outage", "author");
  engineWithout();
  await startApprovedPlan(repo, "p", { origin: "author" });
  const [plan] = await brainstorm.logs.plan.state();
  await brainstorm.logs.plan.edit(plan.id, { sessions: ["approver", "author"] }, "factory", plan.seq);
  spyOn(engineModule, "connectEngine").mockResolvedValue(null);
  await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", requirements: ["REQ b"] }, "user");
  await startApprovedPlan(repo, "p", { origin: "author" });
  const [, ...waveOrigins] = await originsOf(repo, store);
  expect(waveOrigins.sort()).toEqual(["approver", "author"]);
}, 30_000);

test("a start for an earlier owner that is gone too leaves the plan with its last one", async () => {
  const { repo, brainstorm, store } = await authoredPlan("two-takeovers", "last");
  const [plan] = await brainstorm.logs.plan.state();
  await brainstorm.logs.plan.edit(plan.id, { sessions: ["last", "second", "first"] }, "factory", plan.seq);
  engineWithout("last", "second", "first");
  await startApprovedPlan(repo, "p", { origin: "second" });
  expect(await originsOf(repo, store)).toEqual(["last", "last"]);
  const [settled] = await brainstorm.logs.plan.state();
  expect(supervisorOf(settled)).toBe("last");
}, 30_000);

test("a caller the engine cannot tell about takes no plan over", async () => {
  const { repo, brainstorm, store } = await authoredPlan("unknown-caller", "author");
  const getSession = (id: string) => Promise.reject(new EngineError(id === "author" ? "not_found" : "unavailable", "no answer"));
  spyOn(engineModule, "connectEngine").mockResolvedValue({ getSession } as unknown as Engine);
  await startApprovedPlan(repo, "p", { origin: "approver" });
  expect(await originsOf(repo, store)).toEqual(["author", "author"]);
  const [plan] = await brainstorm.logs.plan.state();
  expect(plan!.sessions).toEqual(["author"]);
}, 30_000);

test("a moved thread, known to the engine by another id, keeps its plan", async () => {
  const { repo, store } = await authoredPlan("moved", "author");
  engineWithout("author");
  spyOn(toolServerModule, "readSupervisorBinding").mockImplementation(async (session) =>
    session === "author" ? { session, engineSession: "moved-author", workspace: repo, boundAt: 0 } : null,
  );
  await startApprovedPlan(repo, "p", { origin: "approver" });
  expect(await originsOf(repo, store)).toEqual(["author", "author"]);
}, 30_000);

const failingEngine = { getSession: () => Promise.reject(new EngineError("unavailable", "no answer")) } as unknown as Engine;

for (const [name, engine] of [["unreachable", null], ["failing", failingEngine]] as const) {
  test(`an engine that is ${name} takes no plan from its author`, async () => {
    const { repo, store } = await authoredPlan(`engine-${name}`, "author");
    spyOn(engineModule, "connectEngine").mockResolvedValue(engine);
    await startApprovedPlan(repo, "p", { origin: "approver" });
    expect(await originsOf(repo, store)).toEqual(["author", "author"]);
  }, 30_000);
}

for (const [name, origin] of [["for the deleted session", "author"], ["for no session", undefined]] as const) {
  test(`an automatic start ${name} gives new waves to the session that took the plan over`, async () => {
    const { repo, brainstorm, store } = await authoredPlan(`taken-over-${origin}`, "author");
    engineWithout();
    await startApprovedPlan(repo, "p", { origin: "author" });
    const [plan] = await brainstorm.logs.plan.state();
    await brainstorm.logs.plan.edit(plan.id, { sessions: ["approver", "author"] }, "factory", plan.seq);
    engineWithout("author");
    await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", requirements: ["REQ b"] }, "user");
    await startApprovedPlan(repo, "p", { origin });
    const [, ...waveOrigins] = await originsOf(repo, store);
    expect(waveOrigins.sort()).toEqual(["approver", "author"]);
  }, 30_000);
}

test("a goal added after the plan's session was deleted reports to the session that added it", async () => {
  const { repo, brainstorm, store } = await authoredPlan("orphaned-later", "author");
  engineWithout();
  await startApprovedPlan(repo, "p", { origin: "author" });
  engineWithout("author");
  await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", requirements: ["REQ b"] }, "user");
  await startApprovedPlan(repo, "p", { origin: "approver" });
  const [, ...waveOrigins] = await originsOf(repo, store);
  expect(waveOrigins.sort()).toEqual(["approver", "author"]);
  const [plan] = await brainstorm.logs.plan.state();
  expect(supervisorOf(plan)).toBe("approver");
}, 30_000);
