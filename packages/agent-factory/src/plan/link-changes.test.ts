/** What `linksChanged` (`link-changes.ts`) sets going without a sweep, over real git repos and wave runners run in the test process. */
import { expect, spyOn } from "bun:test";
import { existsSync } from "node:fs";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { caseTests, git, until } from "../base/base-test-kit.ts";
import { useCoreFixture } from "../task/core-test-kit.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, listWaves, readWave, wavePokePath } from "../wave/wave-store.ts";
import { addGoal, commit, goalWave } from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { linksChanged, withLinksChanged } from "./link-changes.ts";
import { readPlanState } from "./plan-state.ts";
import { createPlanStore, isPlanLanded } from "./plan-store.ts";

useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();
const test = caseTests();

const WAIT_MS = 20_000;

/** An approved plan of `repo` whose start made its store. */
async function startedPlan(repo: string, planName: string) {
  const plan = await createPlanStore(repo, planName, repo, undefined);
  const { logs } = await openBrainstorm(repo);
  await logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
  const record = (await logs.plan.state()).find((candidate) => candidate.plan_name === planName)!;
  await logs.plan.edit(record.id, { factory_plans: [plan.plan] }, "factory", record.seq);
  return plan;
}

async function removeLinks(repo: string, goalId: string): Promise<void> {
  const { logs } = await openBrainstorm(repo);
  await logs.specification.edit(goalId, { after: [] }, "user", (await logs.specification.get(goalId))!.seq);
}

/** Calls `linksChanged` for the goal and lets every runner it started end. */
async function actOn(repo: string, goalId: string): Promise<void> {
  await linksChanged(repo, [goalId], {});
  await runners.ended();
}

/** Every wave of `repo` with its stage and the kinds of its events, and the tips of its branches. */
async function stateOf(repo: string) {
  const waves = (await listWaves({ repo, scope: "all" })).map(({ fold, events }) => [fold.id, fold.stage, events.map((event) => event.kind)]);
  return { waves, branches: git(repo, "for-each-ref", "--format=%(refname) %(objectname)", "refs/heads") };
}

test("removing the last link that held a queued wave starts it; a second call changes nothing", async () => {
  const repo = await registeredRepo();
  for (const planName of ["p", "q"]) await startedPlan(repo, planName);
  const upstreamGoal = await addGoal(repo, "q");
  const goal = await addGoal(repo, "p", [upstreamGoal]);
  const upstream = await goalWave(repo, "q", "w1", [upstreamGoal]);
  const queued = await goalWave(repo, "p", "w1", [goal], { isQueued: true });
  await actOn(repo, goal);
  expect((await readWave(queued)).fold.stage).toBe("queued");

  await removeLinks(repo, goal);
  // A started wave's runner lives on, waiting for tasks: it has looked once the poke's marker is gone.
  for (let call = 1; call <= 2; call++) {
    await linksChanged(repo, [goal], {});
    await until(async () => (await readWave(queued)).fold.started && !existsSync(wavePokePath(queued)), WAIT_MS);
    expect((await readWave(queued)).events.filter((event) => event.kind === "start")).toHaveLength(1);
  }
  expect((await listWaves({ repo })).map(({ fold }) => fold.id).toSorted()).toEqual([upstream, queued].toSorted());
}, 60_000);

test("deleting the goal a queued wave links to tells its supervisor", async () => {
  const repo = await registeredRepo();
  for (const planName of ["p", "q"]) await startedPlan(repo, planName);
  const upstreamGoal = await addGoal(repo, "q");
  const goal = await addGoal(repo, "p", [upstreamGoal]);
  await goalWave(repo, "q", "w1", [upstreamGoal]);
  const queued = await goalWave(repo, "p", "w1", [goal], { isQueued: true });
  const brainstorm = await openBrainstorm(repo);

  await withLinksChanged(brainstorm, {}, () => brainstorm.logs.specification.purge(upstreamGoal, "user"));

  const isTold = async () => (await readWave(queued)).events.some((event) => event.kind === "note" && event.by === "upstream");
  await until(isTold, WAIT_MS);
  expect((await readWave(queued)).fold.stage).toBe("queued");
}, 60_000);

test("removing a link that held a finished plan's landing lands it; a second call changes nothing", async () => {
  const repo = await registeredRepo();
  const plan = await startedPlan(repo, "p");
  await startedPlan(repo, "q");
  const upstreamGoal = await addGoal(repo, "q");
  const goal = await addGoal(repo, "p", [upstreamGoal]);
  await goalWave(repo, "q", "w1", [upstreamGoal]);
  const merged = await goalWave(repo, "p", "w1", [goal]);
  commit(plan.worktree, "planned.txt", "planned\n", "feat: planned");
  await appendWaveEvent(merged, { kind: "stage", stage: "merged", reason: null });
  await actOn(repo, goal);
  expect(await isPlanLanded(plan.plan)).toBe(false);

  await removeLinks(repo, goal);
  await actOn(repo, goal);
  await until(() => isPlanLanded(plan.plan), WAIT_MS);
  expect(git(repo, "show", "main:planned.txt")).toBe("planned");

  await runners.ended();
  const [settled, landed] = [await stateOf(repo), (await readPlanState(plan.plan))!.landed];
  await actOn(repo, goal);
  expect([await stateOf(repo), (await readPlanState(plan.plan))!.landed]).toEqual([settled, landed]);
}, 60_000);

test("deleting a goal another plan's merged wave links to tells that wave's supervisor", async () => {
  const repo = await registeredRepo();
  for (const planName of ["p", "q"]) await startedPlan(repo, planName);
  const upstreamGoal = await addGoal(repo, "q");
  const merged = await goalWave(repo, "p", "w1", [await addGoal(repo, "p", [upstreamGoal])]);
  await appendWaveEvent(merged, { kind: "stage", stage: "merged", reason: null });
  const brainstorm = await openBrainstorm(repo);

  const { notes } = await withLinksChanged(brainstorm, {}, () => brainstorm.logs.specification.perform("user", "purge", { id: upstreamGoal }, "user"));
  await runners.ended();

  expect(notes).toEqual([expect.stringContaining(upstreamGoal)]);
  const noted = (await readWave(merged)).events.flatMap((event) => (event.kind === "note" ? [event.text] : []));
  expect(noted).toEqual(notes);
}, 60_000);

test("a goal added to a started plan gets its wave; a second call declares none", async () => {
  // Declared without its runner: it would start an orchestrator no test here looks at.
  const pokes = [spyOn(waveStore, "pokeWaveRunner").mockResolvedValue(), spyOn(waveStore, "pokeWave").mockResolvedValue(true)];
  try {
    const repo = await registeredRepo();
    await startedPlan(repo, "p");
    const first = await addGoal(repo, "p");
    await goalWave(repo, "p", "w1", [first]);
    const added = await addGoal(repo, "p", [first]);
    for (let call = 1; call <= 2; call++) {
      await linksChanged(repo, [added], {});
      const waves = await listWaves({ repo });
      expect(waves.map(({ fold }) => fold.specifications)).toEqual([[first], [added]]);
    }
  } finally {
    for (const poke of pokes) poke.mockRestore();
  }
});
