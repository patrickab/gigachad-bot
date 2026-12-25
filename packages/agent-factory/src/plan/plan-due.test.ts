/**
 * The due plans of a brainstorm (`plan-due.ts`), started for real in the wave fixture's home (`wave-test-kit.ts`) with
 * its faked `pi`; the plans they wait for are plan stores and waves written by hand.
 */
import { expect, spyOn } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import type { WaveStage } from "../answers.ts";
import { withLock } from "../base/lock.ts";
import { loadDefaults } from "../base/settings.ts";
import { callAction } from "../core.ts";
import { git } from "../task/core-test-kit.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, createWave, listWaves, readWave } from "../wave/wave-store.ts";
import { caseDir, commit, declaration, useWaveFixture } from "../wave/wave-test-kit.ts";
import { appendArchitectEvent } from "./architect.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { startDuePlans } from "./plan-due.ts";
import { appendPlanEvent, writeLandingIntent } from "./plan-state.ts";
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
  const plan = async (planName: string, record: { after?: string[]; approved?: "yes" | "no" } = {}, specification: { repo?: string; title?: string } = {}): Promise<string> => {
    await logs.specification.add({ plan_name: planName, title: `feat: ${planName}`, requirements: ["REQ"], ...specification }, "user");
    return (await logs.plan.add({ plan_name: planName, approved: "yes", ...record }, "user")).id;
  };
  /** A started plan, with a wave in `stage` unless null; answers its record id, store and wave. */
  const startedPlan = async (planName: string, stage: WaveStage | null) => {
    const id = await plan(planName);
    const store = `${basename(repo)}/${planName}`;
    await appendPlanEvent(store, { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    await logs.plan.edit(id, { factory_plans: [store] }, "factory", (await logs.plan.get(id))!.seq);
    const waveId = crypto.randomUUID();
    if (stage !== null) {
      await createWave(declaration(waveId, { repo, plan: store, tag: `${planName}/w`, specifications: [] }));
      await appendWaveEvent(waveId, { kind: "stage", stage, reason: null });
    }
    return { id, store, waveId };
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
  await plan("failing", { after: [landed.id] }, { repo: failingRepo });
  await plan("behind-landed", { after: [landed.id] });
  await plan("behind-running", { after: [landed.id, running.id] });
  await plan("draft", { approved: "no" });
  await plan("unlinked");

  const { due } = await startDuePlans(repo, {});

  expect(due.map(({ plan: planName, declared }) => [planName, declared.length])).toEqual([["failing", 0], ["behind-landed", 1], ["unlinked", 1]]);
  expect(due.map(({ error }) => error !== null)).toEqual([true, false, false]);
  const started = (await listWaves({ repo })).filter((wave) => wave.declaration.origin === OWN_SESSION);
  expect(started.map((wave) => wave.declaration.plan).toSorted()).toEqual([`${basename(repo)}/behind-landed`, `${basename(repo)}/unlinked`]);
  expect(await ownerNotes(landed.waveId)).toEqual([expect.stringContaining("(failing)")]);
}, 30_000);

test("a cancelled plan starts nothing behind it and is noted once over two runs at the same time and a later one", async () => {
  const { repo, plan, startedPlan } = await plannedRepo();
  const cancelled = await startedPlan("cancelled", "cancelled");
  const waiting = await plan("waiting", { after: [cancelled.id] });

  const runs = [...(await Promise.all([startDuePlans(repo, {}), startDuePlans(repo, {})])), await startDuePlans(repo, {})];

  expect(runs).toEqual([{ due: [] }, { due: [] }, { due: [] }]);
  expect(await listWaves({ repo })).toHaveLength(1);
  expect(await ownerNotes(cancelled.waveId)).toEqual([expect.stringContaining(waiting)]);
});

test("a due plan whose start is refused is noted once on the plan it waited for", async () => {
  const { repo, plan, landedPlan } = await plannedRepo();
  const landed = await landedPlan("landed");
  await plan("refused", { after: [landed.id] }, { title: "not conventional" });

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

test("plans.start without a plan answers no due plan for a repository without a brainstorm", async () => {
  const repo = join(caseDir, "bare");
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  expect(await callAction("plans.start", { repo }, {})).toEqual({ due: [] });
});
