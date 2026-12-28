/**
 * The due plans of a brainstorm (`plan-due.ts`), started for real in the wave fixture's home (`wave-test-kit.ts`) with
 * its faked `pi`; the plans they wait for are plan stores and waves written by hand.
 */
import { expect, spyOn } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { json, line, Log, record as logRecord } from "memory-store";
import type { WaveStage } from "../answers.ts";
import { lockFile, unlockFile, withLock } from "../base/lock.ts";
import { loadDefaults } from "../base/settings.ts";
import { proofKind, proofsDir } from "../central-worktree/central.ts";
import { callAction } from "../core.ts";
import { git } from "../base/base-test-kit.ts";
import { runnerHolding } from "../task/core-test-kit.ts";
import { waveUpstreams } from "../wave/wave-links.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, createWave, listWaves, readWave } from "../wave/wave-store.ts";
import { caseDir, commit, declaration, standStill, useWaveFixture } from "../wave/wave-test-kit.ts";
import * as architect from "./architect.ts";
import { appendArchitectEvent, architectJob, MAX_CUT_OFF_TURNS } from "./architect.ts";
import { lookBrainstorm, openBrainstorm } from "./brainstorm.ts";
import { startDuePlans } from "./plan-due.ts";
import { landFinishedPlan } from "./plan-stage.ts";
import { planStandings, planStoreWaves } from "./plan-standing.ts";
import { appendPlanEvent, readPlanState, writeLandingIntent } from "./plan-state.ts";
import { createPlanStore, landingLockPath } from "./plan-store.ts";

const test = useWaveFixture();

const OWN_SESSION = "session-of-the-plan";

/** A registered repository whose brainstorm a test fills with plans. */
async function plannedRepo() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = join(caseDir, "repo");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  mkdirSync(join(caseDir, "agent", "factory"), { recursive: true });
  writeFileSync(join(caseDir, "agent", "factory", "models.yaml"), Bun.YAML.stringify(Object.values(loadDefaults().models)));
  commit(repo, "factory.yaml", "gates: []\n", "init");
  await callAction("repos.add", {}, { cwd: repo });
  const { logs } = await openBrainstorm(repo, OWN_SESSION);

  /** An approved plan with one specification in `specificationRepo` ("": this repository); answers its record id. */
  const plan = async (planName: string, record: { approved?: "yes" | "no" } = {}, specification: { repo?: string; title?: string; after?: string[] } = {}): Promise<string> => {
    await logs.specification.add({ plan_name: planName, title: `feat: ${planName}`, requirements: ["REQ"], ...specification }, "user");
    return (await logs.plan.add({ plan_name: planName, approved: "yes", ...record }, "user")).id;
  };
  /** A started plan, with a wave in `stage` that serves its goal unless null; answers its record id, store, goal and wave. */
  const startedPlan = async (planName: string, stage: WaveStage | null) => {
    const id = await plan(planName);
    const [goal] = await logs.specification.query((item) => item.plan_name === planName);
    const store = `${basename(repo)}/${planName}`;
    await appendPlanEvent(store, { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    await logs.plan.edit(id, { factory_plans: [store] }, "factory", (await logs.plan.get(id))!.seq);
    const waveId = crypto.randomUUID();
    if (stage !== null) {
      await createWave(declaration(waveId, { repo, plan: store, tag: `${planName}/w`, specifications: [goal!.id] }));
      await appendWaveEvent(waveId, { kind: "stage", stage, reason: null });
    }
    return { id, store, goal: goal!.id, waveId };
  };
  const landedPlan = async (planName: string) => {
    const started = await startedPlan(planName, "merged");
    await appendPlanEvent(started.store, { kind: "landed", target: "main", commit: "abc" });
    return started;
  };
  return { repo, plan, startedPlan, landedPlan };
}

const ownerNotes = async (waveId: string) => (await readWave(waveId)).events.flatMap((event) => (event.kind === "note" && event.by === "plan_failed" ? [event.text] : []));

test("only the due plans start, as their own session, and one failing start leaves the others started", async () => {
  const { repo, plan, startedPlan, landedPlan } = await plannedRepo();
  const landed = await landedPlan("landed");
  const running = await startedPlan("running", "building");
  const failingRepo = join(caseDir, "failing-repo");
  mkdirSync(failingRepo);
  git(failingRepo, "init", "--quiet", "-b", "main");
  commit(failingRepo, "factory.yaml", "gates: []\n", "init");
  // Git keeps no branch `failing` beside `failing/part`: only creating the plan's central branch fails, no check before it.
  git(failingRepo, "branch", "failing/part");
  await plan("failing", {}, { repo: failingRepo, after: [landed.goal] });
  await plan("behind-landed", {}, { after: [landed.goal] });
  await plan("behind-running", {}, { after: [landed.goal, running.goal] });
  await plan("draft", { approved: "no" });
  await plan("unlinked");

  const { due } = await startDuePlans(repo, {});

  expect(due.map(({ plan: planName, declared }) => [planName, declared.length])).toEqual([["failing", 0], ["behind-landed", 1], ["behind-running", 1], ["unlinked", 1]]);
  expect(due.map(({ error }) => error !== null)).toEqual([true, false, false, false]);
  const started = (await listWaves({ repo })).filter((wave) => wave.declaration.origin === OWN_SESSION);
  expect(started.map((wave) => wave.declaration.plan).toSorted()).toEqual(["behind-landed", "behind-running", "unlinked"].map((planName) => `${basename(repo)}/${planName}`));
  expect(await ownerNotes(landed.waveId)).toEqual([expect.stringContaining("(failing)")]);
}, 30_000);

test("plans whose goals link across unstarted plans all start in one sweep, their waves queued behind the linked goals", async () => {
  const { repo, plan } = await plannedRepo();
  const { logs } = await openBrainstorm(repo);
  const goal = async (planName: string, after: string[]) => (await logs.specification.add({ plan_name: planName, title: "feat: last", requirements: ["REQ"], after }, "user")).id;
  await plan("third");
  const lastOfThird = await goal("third", ["specification-1"]);
  await plan("one", {}, { after: [`${lastOfThird}: its API`] });
  const secondOfOne = await goal("one", ["specification-3"]);
  await plan("two", {}, { after: [lastOfThird] });

  const { due } = await startDuePlans(repo, {});

  expect(due.map(({ plan: planName, declared, error }) => [planName, declared.length, error])).toEqual([["third", 2, null], ["one", 2, null], ["two", 1, null]]);
  const waves = await listWaves({ repo });
  const upstreams = await Promise.all(waves.map(async ({ declaration: { specifications, isQueued }, fold }) => [specifications![0], isQueued ?? false, (await waveUpstreams(fold)).map(({ link }) => link)] as const));
  expect(upstreams.toSorted(([first], [second]) => first!.localeCompare(second!))).toEqual([
    ["specification-1", false, []],
    [lastOfThird, true, [{ id: "specification-1", reason: null }]],
    ["specification-3", true, [{ id: lastOfThird, reason: "its API" }]],
    [secondOfOne, true, [{ id: "specification-3", reason: null }]],
    ["specification-5", true, [{ id: lastOfThird, reason: null }]],
  ]);
}, 30_000);

test("the sweep wakes a queued wave whose upstream is built, not one behind a wave at work", async () => {
  const { repo, startedPlan } = await plannedRepo();
  const { logs } = await openBrainstorm(repo);
  const linkGoal = async (id: string, after: string) => logs.specification.edit(id, { after: [after] }, "user", (await logs.specification.get(id))!.seq);
  const [built, atWork] = [await startedPlan("built", "building"), await startedPlan("at-work", "building")];
  await appendWaveEvent(built.waveId, { kind: "stage", stage: "building", reason: null, built: true });
  const [freed, held] = [await startedPlan("freed", "queued"), await startedPlan("held", "queued")];
  await linkGoal(freed.goal, built.goal);
  await linkGoal(held.goal, atWork.goal);

  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    await startDuePlans(repo, {});
    expect(pokeWave.mock.calls.map(([waveId]) => waveId)).toEqual([freed.waveId]);
  } finally {
    pokeWave.mockRestore();
  }
});

test("a finished plan whose landing links held back is woken once its target holds the upstream", async () => {
  const { repo, startedPlan } = await plannedRepo();
  const { logs } = await openBrainstorm(repo);
  const upstream = await startedPlan("upstream", "building");
  const finished = await startedPlan("finished", "merged");
  await logs.specification.edit(finished.goal, { after: [upstream.goal] }, "user", (await logs.specification.get(finished.goal))!.seq);

  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    await startDuePlans(repo, {});
    expect(pokeWave).not.toHaveBeenCalled();

    const landed = git(repo, "rev-parse", "main");
    await appendWaveEvent(upstream.waveId, { kind: "merge", from: "f".repeat(40), to: landed, ref: landed });
    await appendWaveEvent(upstream.waveId, { kind: "stage", stage: "merged", reason: null });
    await appendPlanEvent(upstream.store, { kind: "landed", target: "main", commit: landed });
    await startDuePlans(repo, {});
    expect(pokeWave.mock.calls.map(([waveId]) => waveId)).toEqual([finished.waveId]);
  } finally {
    pokeWave.mockRestore();
  }
});

test("a goal without a wave gets one once its upstream in another plan's repository merged", async () => {
  const { repo, plan, startedPlan } = await plannedRepo();
  const otherRepo = join(caseDir, "other-repo");
  mkdirSync(otherRepo);
  git(otherRepo, "init", "--quiet", "-b", "main");
  commit(otherRepo, "factory.yaml", "gates: []\n", "init");
  await callAction("repos.add", {}, { cwd: otherRepo });
  const upstream = await startedPlan("upstream", "building");
  await plan("dependent", {}, { repo: otherRepo, after: [upstream.goal] });

  expect(await startDuePlans(repo, {})).toEqual({ due: [{ plan: "dependent", declared: [], error: null }] });
  expect(await startDuePlans(repo, {})).toEqual({ due: [] });

  git(repo, "branch", "upstream");
  const merged = git(repo, "rev-parse", "main");
  await appendWaveEvent(upstream.waveId, { kind: "merge", from: "f".repeat(40), to: merged, ref: merged });
  await appendWaveEvent(upstream.waveId, { kind: "stage", stage: "merged", reason: null });
  expect(await startDuePlans(repo, {})).toEqual({ due: [{ plan: "dependent", declared: ["dependent/specification-2"], error: null }] });
  const [wave] = await listWaves({ repo: otherRepo });
  expect(wave!.declaration.dependencies).toEqual([{ repo, commit: merged }]);
}, 30_000);

test("a due plan whose start is refused is noted once on the plan its goal links to", async () => {
  const { repo, plan, landedPlan } = await plannedRepo();
  const landed = await landedPlan("landed");
  await plan("refused", {}, { title: "not conventional", after: [landed.goal] });

  await startDuePlans(repo, {});
  await startDuePlans(repo, {});

  expect(await ownerNotes(landed.waveId)).toEqual([expect.stringContaining("not conventional")]);
});

test("a start cut off before its first wave is completed, but a plan whose architect failed is not started again", async () => {
  const { repo, plan, startedPlan } = await plannedRepo();
  const { store } = await startedPlan("architect-failed", null);
  await appendArchitectEvent(store, { kind: "turn", id: "turn-1", origin: null });
  await appendArchitectEvent(store, { kind: "end", id: "turn-1", state: "failed", error: "no answer" });
  const cutOffId = await plan("cut-off");
  const { plan: cutOffStore } = await createPlanStore(repo, "cut-off", repo, undefined);
  const { logs } = await openBrainstorm(repo);
  await logs.plan.edit(cutOffId, { factory_plans: [cutOffStore] }, "factory", (await logs.plan.get(cutOffId))!.seq);

  const { due } = await startDuePlans(repo, {});

  expect(due).toEqual([{ plan: "cut-off", declared: [expect.stringContaining("cut-off/")], error: null }]);
});

test("a cut-off architect turn is started again up to the limit, not while it lives and not after it failed", async () => {
  const { repo, plan } = await plannedRepo();
  const id = await plan("p");
  const { plan: store } = await createPlanStore(repo, "p", repo, undefined);
  const { logs } = await openBrainstorm(repo);
  await logs.plan.edit(id, { factory_plans: [store], architect: "yes" }, "factory", (await logs.plan.get(id))!.seq);
  const beginTurn = (turn: string) => appendArchitectEvent(store, { kind: "turn", id: turn, origin: null });
  const startArchitect = spyOn(architect, "startArchitect").mockResolvedValue(true);
  /** How often one sweep starts the architect. */
  const startsInSweep = async () => {
    startArchitect.mockClear();
    await startDuePlans(repo, {});
    return startArchitect.mock.calls.length;
  };
  try {
    await beginTurn("failed");
    await appendArchitectEvent(store, { kind: "end", id: "failed", state: "failed", error: "no answer" });
    expect(await startsInSweep()).toBe(0);

    await beginTurn("cut-off-1");
    const { lock } = architectJob.files(store);
    expect(await withLock(lock, "the architect is busy", 0, startsInSweep)).toBe(0);
    expect(await startsInSweep()).toBe(1);

    for (let turn = 2; turn < MAX_CUT_OFF_TURNS; turn++) await beginTurn(`cut-off-${turn}`);
    expect(await startsInSweep()).toBe(1);
    await beginTurn(`cut-off-${MAX_CUT_OFF_TURNS}`);
    expect(await startsInSweep()).toBe(0);
  } finally {
    startArchitect.mockRestore();
  }
});

test("a cut-off architect of a store without waves is started again beside another store's merged wave", async () => {
  const { repo, plan } = await plannedRepo();
  const otherRepo = join(caseDir, "other-repo");
  mkdirSync(otherRepo);
  git(otherRepo, "init", "--quiet", "-b", "main");
  commit(otherRepo, "factory.yaml", "gates: []\n", "init");
  // A plan name of its own: the file's tests share the folder their central worktrees are made in.
  const id = await plan("split");
  const { logs } = await openBrainstorm(repo);
  await logs.specification.add({ plan_name: "split", title: "feat: other", requirements: ["REQ"], repo: otherRepo }, "user");
  const { plan: mergedStore } = await createPlanStore(repo, "split", repo, undefined);
  const { plan: cutOffStore } = await createPlanStore(otherRepo, "split", repo, undefined);
  await logs.plan.edit(id, { factory_plans: [mergedStore, cutOffStore], architect: "yes" }, "factory", (await logs.plan.get(id))!.seq);
  await appendArchitectEvent(mergedStore, { kind: "turn", id: "done", origin: null });
  await appendArchitectEvent(mergedStore, { kind: "end", id: "done", state: "done", decisions: [], specifications: [] });
  const [specification] = await logs.specification.query((item) => item.title === "feat: split");
  const waveId = crypto.randomUUID();
  await createWave(declaration(waveId, { repo, plan: mergedStore, tag: "split/w", specifications: [] }));
  await appendWaveEvent(waveId, { kind: "update", specifications: [specification!.id] });
  await appendWaveEvent(waveId, { kind: "stage", stage: "merged", reason: null });
  await appendArchitectEvent(cutOffStore, { kind: "turn", id: "cut-off", origin: null });
  const startArchitect = spyOn(architect, "startArchitect").mockResolvedValue(true);
  try {
    const { lock } = architectJob.files(cutOffStore);
    expect(await withLock(lock, "the architect is busy", 0, () => startDuePlans(repo, {}))).toEqual({ due: [] });

    expect(await startDuePlans(repo, {})).toEqual({ due: [{ plan: "split", declared: [], error: null }] });
    expect(startArchitect.mock.calls.map(([store]) => store)).toEqual([cutOffStore]);
    expect(await listWaves({ plan: mergedStore })).toHaveLength(1);

    await appendArchitectEvent(cutOffStore, { kind: "end", id: "cut-off", state: "failed", error: "no answer" });
    expect(await startDuePlans(repo, {})).toEqual({ due: [] });
  } finally {
    startArchitect.mockRestore();
  }
});

test("a plan is woken once the blocked wave beside its merged one was removed", async () => {
  const { repo, startedPlan } = await plannedRepo();
  const { logs } = await openBrainstorm(repo);
  const { store, waveId } = await startedPlan("p", "merged");
  const [specification] = await logs.specification.query((item) => item.plan_name === "p");
  await appendWaveEvent(waveId, { kind: "update", specifications: [specification!.id] });
  const blocked = crypto.randomUUID();
  await createWave(declaration(blocked, { repo, plan: store, tag: "p/blocked", specifications: [] }));
  await appendWaveEvent(blocked, { kind: "stage", stage: "blocked", reason: "gates" });

  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    await startDuePlans(repo, {});
    expect(pokeWave).not.toHaveBeenCalled();

    await callAction("waves.remove", { id: blocked }, { cwd: repo });
    pokeWave.mockClear();
    await startDuePlans(repo, {});
    expect(pokeWave.mock.calls.map(([woken]) => woken)).toEqual([waveId]);
  } finally {
    pokeWave.mockRestore();
  }
});

test("a plan that read stuck because its wave stood still is woken to land once that wave merged", async () => {
  const { repo, startedPlan } = await plannedRepo();
  const { id, waveId } = await startedPlan("p", "building");
  await standStill(waveId);
  const standing = async () => {
    const brainstorm = await openBrainstorm(repo);
    const look = await lookBrainstorm(brainstorm);
    return (await planStandings(brainstorm, look, await planStoreWaves(look))).get(id)!.state;
  };

  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    expect(await standing()).toBe("stuck");
    await startDuePlans(repo, {});
    expect(pokeWave).not.toHaveBeenCalled();

    await appendWaveEvent(waveId, { kind: "stage", stage: "merged", reason: null });
    expect(await standing()).toBe("running");
    await startDuePlans(repo, {});
    expect(pokeWave.mock.calls.map(([woken]) => woken)).toEqual([waveId]);
  } finally {
    pokeWave.mockRestore();
  }
});

test("a landed plan whose store has no waves is not started again", async () => {
  const { repo, startedPlan } = await plannedRepo();
  const { store } = await startedPlan("landed", null);
  await appendPlanEvent(store, { kind: "landed", target: "main", commit: "abc" });

  expect(await startDuePlans(repo, {})).toEqual({ due: [] });
});

test("an interrupted landing wakes the plan's last ended wave, and no wave of any other plan", async () => {
  const { repo, startedPlan, landedPlan } = await plannedRepo();
  const landedCommit = git(repo, "rev-parse", "main");
  const intend = (store: string, commit: string) => writeLandingIntent(store, { commit, wavesReadAt: new Date().toISOString(), newlyCovered: [], renderError: null });
  await landedPlan("landed");
  await startedPlan("running", "building");
  const unmoved = await startedPlan("target-unmoved", "merged");
  // Unfinished, so that only an interrupted landing could wake it.
  await createWave(declaration(crypto.randomUUID(), { repo, plan: unmoved.store, tag: "target-unmoved/open", specifications: [] }));
  await intend(unmoved.store, git(repo, "commit-tree", "main^{tree}", "-m", "feat: never landed"));
  const landing = await startedPlan("still-landing", "merged");
  await intend(landing.store, landedCommit);
  const recorded = await landedPlan("interrupted-after-record");
  await intend(recorded.store, landedCommit);
  const interrupted = await startedPlan("interrupted", "merged");
  await intend(interrupted.store, landedCommit);
  const lastEnded = crypto.randomUUID();
  await createWave(declaration(lastEnded, { repo, plan: interrupted.store, tag: "interrupted/last", specifications: [] }));
  await appendWaveEvent(lastEnded, { kind: "stage", stage: "merged", reason: null });

  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    await withLock(landingLockPath(landing.store), "landing", 0, () => startDuePlans(repo, {}));
    expect(pokeWave.mock.calls.map(([waveId]) => waveId).toSorted()).toEqual([recorded.waveId, lastEnded].toSorted());
  } finally {
    pokeWave.mockRestore();
  }
});

/** Records a running proof of `branch`, this process standing in for its runner; answers its lock. */
async function runningProof(repo: string, branch: string): Promise<string> {
  const id = crypto.randomUUID();
  const fields = { repo: line(), branch: line(), commit: line(), origin: line(), dependencies: json({ nullable: true }) };
  await new Log(logRecord("proof", { describe: "a proof", fields }), join(proofsDir(), `${id}.jsonl`), {}).add({ repo, branch, commit: "abc", origin: "", dependencies: null }, "factory");
  const { lock } = proofKind.files(id);
  mkdirSync(dirname(lock), { recursive: true });
  await lockFile(lock, "the proof is busy");
  return lock;
}

test("a finished plan whose landing died is woken, one that is worked on, failed or is unfinished is not", async () => {
  const { repo, startedPlan } = await plannedRepo();
  const { logs } = await openBrainstorm(repo);
  /** A plan whose one wave, given its specification after its declaration, merged. */
  const finishedPlan = async (planName: string) => {
    const started = await startedPlan(planName, null);
    const [specification] = await logs.specification.query((item) => item.plan_name === planName);
    await createWave(declaration(started.waveId, { repo, plan: started.store, tag: `${planName}/w`, specifications: [] }));
    await appendWaveEvent(started.waveId, { kind: "update", specifications: [specification!.id] });
    await appendWaveEvent(started.waveId, { kind: "stage", stage: "merged", reason: null });
    return started;
  };
  const leftUnlanded = await finishedPlan("left-unlanded");
  const proving = await finishedPlan("proving");
  const proofLock = await runningProof(repo, "proving");
  const live = await finishedPlan("live");
  const runner = await runnerHolding(waveStore.waveLockPath(live.waveId), live.waveId, process.env, "setInterval(() => {}, 1000)");
  const failed = await finishedPlan("failed");
  await appendPlanEvent(failed.store, { kind: "landing_failed", reason: "the gate is red" });
  const noted = await finishedPlan("noted");
  const building = await finishedPlan("building");
  const openWave = crypto.randomUUID();
  await createWave(declaration(openWave, { repo, plan: building.store, tag: "building/open", specifications: [] }));
  await appendWaveEvent(openWave, { kind: "stage", stage: "building", reason: null });

  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    // A failure the plan's log does not hold: the note alone tells of it.
    await landFinishedPlan((await readWave(noted.waveId)).fold, () => Promise.reject(new Error("git failed")));
    expect((await readPlanState(noted.store))!.landingFailure).toBeNull();
    expect(await ownerNotes(noted.waveId)).toEqual([expect.stringContaining("git failed")]);
    pokeWave.mockClear();
    await startDuePlans(repo, {});
    expect(pokeWave.mock.calls.map(([waveId]) => waveId)).toEqual([leftUnlanded.waveId]);

    // The proof's runner is gone: nothing works on that plan any more.
    await unlockFile(proofLock);
    pokeWave.mockClear();
    await startDuePlans(repo, {});
    expect(pokeWave.mock.calls.map(([waveId]) => waveId)).toEqual([leftUnlanded.waveId, proving.waveId]);
  } finally {
    pokeWave.mockRestore();
    runner.kill();
    await runner.exited;
  }
});

test("plans.start without a plan answers no due plan for a repository without a brainstorm", async () => {
  const repo = join(caseDir, "bare");
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  expect(await callAction("plans.start", { repo }, {})).toEqual({ due: [] });
});
