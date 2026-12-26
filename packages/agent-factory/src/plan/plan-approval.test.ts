/**
 * The approval of a plan as its run facts show it: each plan store it creates records its spec inputs once; a
 * cross-repository dependency's merged commit is the dependent wave's fixed dependency, its plan's central branch is pushed to
 * its upstream, again after a refused push, and both are named in the dependent's goal; a later wave of that store gets the
 * store's dependencies.
 * Its start: behind the plans it waits for, once whatever calls race, and completed after it was cut off.
 * What a started plan refuses: its deletion while it is built, and moving a specification that has a wave.
 * Uses the wave fixture (`wave-test-kit.ts`) for a home with a faked `pi`.
 */
import { afterEach, beforeEach, expect, mock, spyOn } from "bun:test";
import { existsSync, mkdirSync, renameSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { memoryStoreRoot } from "../base/store.ts";
import { machineName, readRunFacts, recordRunFact } from "../base/run-facts.ts";
import { loadDefaults } from "../base/settings.ts";
import { proofsOfCommit } from "../central/proof.ts";
import { callAction } from "../core.ts";
import { git } from "../base/base-test-kit.ts";
import { declareWave } from "../wave/wave-declare.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, createWave, listWaves, waveLogPath } from "../wave/wave-store.ts";
import { caseDir, commit, declaration, useWaveFixture } from "../wave/wave-test-kit.ts";
import { openBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { performUserCall, startApprovedPlan } from "./plan-approval.ts";
import { appendPlanEvent, readPlanState } from "./plan-state.ts";
import { createPlanStore, specificationMarkdown, WAVE_PLAN_STEPS } from "./plan-store.ts";

const test = useWaveFixture();

// The approval declares its waves and looks at them again without their runners: each would start an orchestrator that
// only the test of a missing runner looks at.
beforeEach(() => {
  spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  spyOn(waveStore, "pokeWaveRunner").mockResolvedValue();
});
afterEach(() => mock.restore());

const FACTORY_YAML = "gates: []\n";
const HEADED_SOURCE = "/** Says hello. */\nexport const hello = 1;\n";
const BARE_SOURCE = "export const bare = 2;\n";

/** A new repository `name` of the case, its `main` holding factory.yaml `config`, unregistered. */
function initRepo(name: string, config = FACTORY_YAML): string {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = join(caseDir, name);
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  mkdirSync(join(caseDir, "agent", "factory"), { recursive: true });
  writeFileSync(join(caseDir, "agent", "factory", "models.yaml"), Bun.YAML.stringify(Object.values(loadDefaults().models)));
  return repo;
}

/** A registered repository `name` with its brainstorm. */
async function plannedRepo(name: string): Promise<{ repo: string; brainstorm: Brainstorm }> {
  const repo = initRepo(name);
  commit(repo, "factory.yaml", FACTORY_YAML, "init");
  await callAction("repos.add", {}, { cwd: repo });
  return { repo, brainstorm: await openBrainstorm(repo) };
}

/** An approved plan `planName` of one specification; answers its record id. */
async function approvedPlan({ logs }: Brainstorm, planName: string, after: string[] = []): Promise<string> {
  await logs.specification.add({ plan_name: planName, title: "feat: a", today: [], requirements: ["REQ a"], constraints: [] }, "user");
  return (await logs.plan.add({ plan_name: planName, approved: "yes", after }, "user")).id;
}

const waveTags = async (repo: string) => (await listWaves({ repo })).map((wave) => wave.declaration.tag);

test("an approved plan behind an unlanded one gets no store and no wave and says what it waits for; it starts once that one landed", async () => {
  const { repo, brainstorm } = await plannedRepo("behind");
  const firstId = await approvedPlan(brainstorm, "first");
  const secondId = await approvedPlan(brainstorm, "second", [firstId]);
  await startApprovedPlan(repo, "first", {});

  const held = await startApprovedPlan(repo, "second", {});
  expect(held).toEqual({ declared: [], updated: [], waiting: [], waitsFor: expect.stringContaining(firstId) });
  expect((await brainstorm.logs.plan.get(secondId))!.factory_plans).toEqual([]);
  expect(existsSync(join(memoryStoreRoot(), basename(repo), "second"))).toBe(false);
  expect(await waveTags(repo)).toEqual(["first/specification-1"]);

  await appendPlanEvent(`${basename(repo)}/first`, { kind: "landed", target: "main", commit: git(repo, "rev-parse", "main") });
  expect(await startApprovedPlan(repo, "second", {})).toEqual({ declared: ["second/specification-2"], updated: [], waiting: [], waitsFor: null });
}, 30_000);

test("a wave started on the commit another plan landed starts no gate proof", async () => {
  const { repo, brainstorm } = await plannedRepo("landed-tip");
  const firstId = await approvedPlan(brainstorm, "first");
  await approvedPlan(brainstorm, "second", [firstId]);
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

  expect(await startApprovedPlan(repo, "p", {})).toEqual({ declared: [], updated: [], waiting: [], waitsFor: null });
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
  const from = serving.fold.specifications!.concat(moved);
  await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: c", today: [], requirements: ["REQ c"], constraints: [], from }, "user");

  expect((await startApprovedPlan(repo, "p", {})).declared).toEqual(["p/specification-3"]);
  expect((await listWaves({ repo })).at(-1)!.fold.after).toEqual([serving.declaration.id]);
}, 30_000);

const USER_CONTEXT = { origin: "user-session" };

test("renaming an approved plan that waits moves its specifications with it; a started plan keeps its name", async () => {
  const { repo, brainstorm } = await plannedRepo("renamed");
  const firstId = await approvedPlan(brainstorm, "first");
  const secondId = await approvedPlan(brainstorm, "second", [firstId]);
  await brainstorm.logs.specification.add({ plan_name: "second", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
  await startApprovedPlan(repo, "first", {});
  const rename = async (id: string, planName: string) => {
    const { seq } = (await brainstorm.logs.plan.get(id))!;
    return performUserCall(brainstorm, "plan", { op: "edit", id, based_on_seq: seq, data: { plan_name: planName } }, USER_CONTEXT);
  };
  const specificationNames = async () => (await brainstorm.logs.specification.state()).map((specification) => specification.plan_name);

  expect(await rename(secondId, "later")).toMatchObject({ item: { plan_name: "later" }, started: null });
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

test("a running or stuck plan is not deleted; a landed, a cancelled and a never started one is", async () => {
  const { repo, brainstorm } = await plannedRepo("deleted");
  const purge = (id: string) => performUserCall(brainstorm, "plan", { op: "purge", id }, USER_CONTEXT);
  const planIds = async () => (await brainstorm.logs.plan.state()).map((plan) => plan.id);
  const landing = await approvedPlan(brainstorm, "landing");
  const cancelled = await approvedPlan(brainstorm, "cancelled");
  const unstarted = await approvedPlan(brainstorm, "unstarted", [landing]);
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
  const plan = (await brainstorm.logs.plan.get(await approvedPlan(brainstorm, "p")))!;
  const store = `${basename(repo)}/p`;
  await brainstorm.logs.plan.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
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
  const plan = (await brainstorm.logs.plan.get(await approvedPlan(brainstorm, "p")))!;
  const store = `${basename(repo)}/p`;
  await brainstorm.logs.plan.edit(plan.id, { factory_plans: [store] }, "factory", plan.seq);
  await createPlanStore(repo, "p", repo, undefined);
  const [specification] = await brainstorm.logs.specification.state();
  const waveId = crypto.randomUUID();
  const branch = "p-p-specification-1";
  git(repo, "branch", branch, "p");
  // The specification's own title and goal: a changed goal would start the runner too.
  const goal = specificationMarkdown({ ...specification, repo });
  await createWave(declaration(waveId, { repo, plan: store, tag: "p/specification-1", title: specification.title, goal, specifications: [specification.id], branch, target: "p", base: git(repo, "rev-parse", "p") }));
  expect(existsSync(waveLogPath(waveId))).toBe(false);

  expect(await startApprovedPlan(repo, "p", {})).toEqual({ declared: [], updated: [], waiting: [], waitsFor: null });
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
  const dependencyRepo = initRepo(`${planName}-dependency`);
  commit(dependencyRepo, "factory.yaml", config, "init");
  const remote = join(caseDir, `${planName}-remote.git`);
  git(caseDir, "init", "--quiet", "--bare", "-b", "main", remote);
  git(dependencyRepo, "remote", "add", "origin", remote);
  git(dependencyRepo, "push", "--quiet", "--set-upstream", "origin", "main");
  const dependentRepo = initRepo(`${planName}-dependent`);
  commit(dependentRepo, "factory.yaml", FACTORY_YAML, "init");
  for (const repo of [dependencyRepo, dependentRepo]) await callAction("repos.add", {}, { cwd: repo });
  const brainstorm = await openBrainstorm(dependencyRepo);
  const dependency = await brainstorm.logs.specification.add({ plan_name: planName, title: "feat: a", today: [], requirements: ["REQ a"], constraints: [] }, "user");
  await brainstorm.logs.specification.add({ plan_name: planName, title: "feat: b", today: [], requirements: ["REQ b"], constraints: [], from: [dependency.id], repo: dependentRepo }, "user");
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
  const repo = initRepo("inputs");
  writeFileSync(join(repo, "binary.dat"), Buffer.from([1, 0, 2]));
  writeFileSync(join(repo, "headed.ts"), HEADED_SOURCE);
  writeFileSync(join(repo, "bare.ts"), BARE_SOURCE);
  commit(repo, "factory.yaml", FACTORY_YAML, "init");
  await callAction("repos.add", {}, { cwd: repo });
  const brainstorm = await openBrainstorm(repo);
  const estimated = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: a", today: [], requirements: ["REQ a1", "REQ a2"], constraints: [], estimate: "two days" }, "user");
  const unestimated = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", today: ["today"], requirements: ["REQ b"], constraints: [] }, "user");
  await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");

  await startApprovedPlan(repo, "p", {});
  await startApprovedPlan(repo, "p", {});

  const store = `${basename(repo)}/p`;
  const [wave] = await listWaves({ repo });
  // The wave's own fact names its plan, which a wave-scoped read follows to the plan's spec inputs.
  await recordRunFact({ fact: "wave", at: new Date().toISOString(), wave: wave.declaration.id, plan: store, repo, base: "main", factoryYaml: null });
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
