/**
 * The approval of a plan's specifications: `startApprovedPlan` (idempotent) gives an approved plan a store per
 * repository, a wave per specification once those it builds on have theirs, and changed goals to waves that still take
 * one; an edit of a specification whose wave reviews, merges or merged is refused, and so is moving one with a wave to
 * another plan (`requireSpecificationEditable`); a started plan is deleted only once it landed or was cancelled
 * (`purgePlan`).
 * What refuses a start is `plan-startable.ts`; whether the plans it waits for have landed is `plan-standing.ts`.
 * - A plan starts by naming its stores in its record (`claimPlanStart`), under the lock that writes of links, approvals
 *   and names take, before anything of the start exists: a call that finds a claimed store, a wave's central branch or its runner
 *   missing or half made completes it
 * - Run after each brainstorm write of a plan or specification (`brainstorm.call` through `performUserCall`, the
 *   brainstorm session), after an architect's done turn (`architect-runner.ts`), after a landing (`plan-landing.ts`) and
 *   after every final plan wave (the wave runner's plan stage, `landFinishedPlan` in `plan-stage.ts`)
 * - It runs whole in the current release, as `plans.start` there when this process runs another one (`startInRelease`,
 *   contract release-starts): the waves it declares keep the dependencies `waves.start` has no param for
 * - A store whose architect is pending gets no wave yet: its architect starts and runs the approval again
 * - A specification building on one of another repository starts once that wave merged into its plan's central branch;
 *   its wave gets that repository's commit as a dependency (`waveDependencies`, contract dependency-checkouts), fixed at
 *   declaration
 * - Its goal names each dependency's `.deps/` path, commit and pushed ref (`waveGoal`), rendered from the wave's fixed
 *   dependencies alike at declaration and update so an unchanged plan updates none; the central branch of the
 *   dependency's plan is pushed to its repository's upstream once per commit, a refused push again by the next run
 *   (`pushedPlanCentral`)
 * - A wave serves the specifications its fold names (`waves.update` may have changed them); its goal follows only those
 *   it was declared for
 * - A plan stuck with specifications no wave can start for, and nothing running, notes the supervisor once per stuck
 *   state on its most recently ended wave (`noteStuckPlan`)
 * - A store it creates records its spec inputs (contract run-facts `PlanSpecInputs`); a failure to measure them is a
 *   tool failure of the factory, never a failed approval
 */
import { readFile } from "node:fs/promises";
import { basename, join } from "node:path";
import type { Item } from "memory-store";
import { noteStates } from "memory-store/repo-map";
import { card } from "../base/card.ts";
import { git, isAncestor, nulList } from "../base/git.ts";
import { withLock } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import type { MapCoverage } from "../answers.ts";
import { appendToolFailure, recordRunFact } from "../base/run-facts.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { factoryHome } from "../base/home.ts";
import { loadTaskFiles } from "../base/config.ts";
import { errorText, FactoryError, ifMissing, writeAtomic } from "../base/util.ts";
import type { BrainstormRecordName, PlanState, SpecificationContracts, WaveDependency, WaveStage } from "../answers.ts";
import { removeLeftover, RULES } from "../central/central.ts";
import { pushPlanCentral } from "../task/land-hook.ts";
import { localBranchExists, type RunnerEnv } from "../task/launch.ts";
import { waveClosed, waveFinal, type WaveFile, type WaveFold } from "../wave/wave-record.ts";
import { listWaves, liveWaveRunners, noteToSupervisor, pokeWave, readWave, storeDependencies } from "../wave/wave-store.ts";
import { declareWave, waveCentralBranchName } from "../wave/wave-declare.ts";
import { updateWave } from "../wave/wave-update.ts";
import { architectContracts, architectPending, startArchitect } from "./architect.ts";
import { findBrainstorm, lookBrainstorm, sessionsOf, withPlanRecordsLock, type Brainstorm } from "./brainstorm.ts";
import { planStandings, planStoreWaves, type PlanStanding } from "./plan-standing.ts";
import { approvedSpecifications, requireStartable, storeOf, type ApprovedPlan, type ApprovedSpecification } from "./plan-startable.ts";
import { readPlanState, runDir } from "./plan-state.ts";
import { createPlanStore, lastEndedWave, specificationMarkdown, specificationRepo, WAVE_PLAN_STEPS } from "./plan-store.ts";

const USER_ROLE = "user";

/** Whether a wave in `stage` takes a new goal: the rule `waves.update` refuses a goal by. */
const takesGoal = (stage: WaveStage) => !waveFinal(stage) && !waveClosed(stage) && stage !== "reviewing";

/** Git modes of the tracked entries that are files, not symlinks or submodules. */
const FILE_MODES = new Set(["100644", "100755"]);
const NUL_BYTE = 0;

/** The tracked text files of `repo` (a NUL byte marks a binary one, as git judges it) and their characters. */
async function repositorySize(repo: string, paths: string[]): Promise<{ sourceFiles: number; sourceChars: number }> {
  let sourceFiles = 0;
  let sourceChars = 0;
  for (const path of paths) {
    // A tracked file deleted in the working tree is no source of the plan's start.
    const content = await ifMissing(readFile(join(repo, path)), null);
    if (content === null || content.includes(NUL_BYTE)) continue;
    sourceFiles += 1;
    sourceChars += content.toString("utf8").length;
  }
  return { sourceFiles, sourceChars };
}

/** The file counts of `paths` per note state of repo-map; a path that is no file of its module tree counts in none. */
async function mapCoverage(repo: string, paths: string[]): Promise<MapCoverage> {
  const coverage: MapCoverage = { unexplored: 0, stale: 0, check: 0, current: 0 };
  for (const entry of await noteStates(repo, paths)) coverage[entry.status.state] += 1;
  return coverage;
}

/** Records the spec inputs of the new plan store `store`: its specifications, and `repo`'s size and map coverage now. */
async function recordSpecInputs(store: string, repo: string, specifications: ApprovedSpecification[]): Promise<void> {
  try {
    const at = new Date().toISOString();
    const stagedEntries = nulList(await git(runCommand, repo, ["ls-files", "--stage", "-z"]));
    const trackedFiles = stagedEntries.filter((entry) => FILE_MODES.has(entry.split(" ")[0])).map((entry) => entry.slice(entry.indexOf("\t") + 1));
    const map = await mapCoverage(repo, trackedFiles);
    const size = await repositorySize(repo, trackedFiles);
    const storeSpecifications = specifications.filter((specification) => specification.repo === repo);
    const specificationInputs = storeSpecifications.map((specification) => ({
      id: specification.id,
      requirements: specification.requirements.length,
      textChars: specificationMarkdown(specification).length,
      estimate: specification.estimate,
    }));
    await recordRunFact({ fact: "spec_inputs", plan: store, at, repo: { ...size, map }, specifications: specificationInputs });
  } catch (error) {
    await appendToolFailure(null, { tool: "run-facts", action: "spec_inputs", error: errorText(error), agent: "" }, "factory");
  }
}

/** The standing of the plan `planId` now; undefined when no live record has that id. */
async function standingOf(brainstorm: Brainstorm, planId: string): Promise<PlanStanding | undefined> {
  const look = await lookBrainstorm(brainstorm);
  const standings = await planStandings(brainstorm, look, await planStoreWaves(look));
  return standings.get(planId);
}

/** What the plan `planId` waits for by its links; null when nothing holds it back. */
async function awaitedPlans(brainstorm: Brainstorm, planId: string): Promise<string | null> {
  const { state, why } = (await standingOf(brainstorm, planId))!;
  return state === "ready" ? null : why;
}

/** `approved`: the plan whose start is claimed, null when it does not start; `waitsFor`: the plans that hold it back. */
type PlanClaim = { approved: ApprovedPlan; waitsFor: null } | { approved: null; waitsFor: string | null };

/**
 * Claims the start of the approved plan `planName`: names a store per repository of its specifications in its record,
 * which marks it as started, before any of them exists. Every refusal comes before the claim, also when it has to wait.
 */
function claimPlanStart(brainstorm: Brainstorm, planName: string): Promise<PlanClaim> {
  return withPlanRecordsLock(brainstorm.repo, async () => {
    const approved = await approvedSpecifications(brainstorm, planName);
    if (approved === null) return { approved: null, waitsFor: null };
    await requireStartable(planName, approved);
    const { plan, specifications } = approved;
    const claimedStores = plan.factory_plans as string[];
    const repos = [...new Set(specifications.map((specification) => specification.repo))];
    const unclaimedRepos = repos.filter((repo) => !claimedStores.includes(storeOf(repo, planName)));

    const isStarted = claimedStores.length > 0;
    const waitsFor = isStarted ? null : await awaitedPlans(brainstorm, plan.id);
    if (waitsFor !== null) return { approved: null, waitsFor };

    if (unclaimedRepos.length > 0) {
      const newStores = new Set(unclaimedRepos.map((repo) => storeOf(repo, planName)));
      await brainstorm.logs.plan.edit(plan.id, { factory_plans: [...claimedStores, ...newStores] }, "factory", plan.seq, `the approval starts ${[...newStores].join(", ")}`);
    }
    return { approved, waitsFor: null };
  });
}

/** Creates the claimed plan stores that do not exist yet; a created store records its spec inputs. */
async function createMissingStores(brainstorm: Brainstorm, planName: string, specifications: ApprovedSpecification[], origin: string | undefined): Promise<void> {
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    const store = storeOf(repo, planName);
    if ((await readPlanState(store)) !== null) continue;
    await createPlanStore(repo, planName, brainstorm.repo, origin);
    await recordSpecInputs(store, repo, specifications);
  }
}

/** The waves of `store` in `repo` by the specification ids they serve now, in any stage; a cancelled one only where no other serves the id. */
async function storeWaves(repo: string, store: string): Promise<Map<string, WaveFold>> {
  const waves = new Map<string, WaveFold>();
  for (const { fold } of await listWaves({ repo, plan: store })) {
    for (const id of fold.specifications ?? []) {
      const isReplaced = fold.stage === "cancelled" && waves.has(id);
      if (!isReplaced) waves.set(id, fold);
    }
  }
  return waves;
}

/** Each specification's wave: the wave of its store that serves it, in any stage. */
async function specificationWaves(planName: string, specifications: ApprovedSpecification[]): Promise<Map<string, WaveFold>> {
  const waves = new Map<string, WaveFold>();
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    for (const [id, wave] of await storeWaves(repo, storeOf(repo, planName))) waves.set(id, wave);
  }
  return waves;
}

/**
 * Throws `refused` when `changes` may not be written to the specification `id`: its wave takes no new goal any more
 * (reviewing, merging, merged), or they move it to another plan although it has a wave. A cancelled wave refuses nothing.
 */
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string, changes: Record<string, unknown> | undefined): Promise<void> {
  const item = (await brainstorm.logs.specification.state()).find((candidate) => candidate.id === id);
  if (item === undefined) return;
  // A repository that does not resolve has no wave, and an edit must stay possible to correct it.
  const repo = await specificationRepo(brainstorm, item).catch(() => null);
  if (repo === null) return;
  const wave = (await storeWaves(repo, storeOf(repo, item.plan_name as string))).get(id);
  if (wave === undefined || wave.stage === "cancelled") return;
  const isMoved = changes?.plan_name !== undefined && changes.plan_name !== item.plan_name;
  if (isMoved) throw new FactoryError("refused", `${id} has the wave ${wave.tag} (${wave.stage}) and stays in the plan ${item.plan_name}: cancel that wave first, or add a new specification to the other plan`);
  if (takesGoal(wave.stage)) return;
  throw new FactoryError("refused", `${id}'s wave ${wave.tag} is ${wave.stage} and takes no new goal: add a new specification for the change`);
}

/** Whether the wave of a specification another one builds on lets it start: same repository by `after`, else merged into the central branch of its plan. */
function isDependencyReady(dependency: WaveFold | undefined, repo: string): boolean {
  if (dependency === undefined) return false;
  if (dependency.repo === repo) return dependency.stage !== "cancelled";
  return dependency.stage === "merged";
}

/** The specifications of other repositories `specification` builds on that have a wave, with that wave. */
function crossRepoBuildsOn(specification: ApprovedSpecification, byId: Map<string, ApprovedSpecification>, waves: Map<string, WaveFold>): { dependency: ApprovedSpecification; wave: WaveFold }[] {
  const withWave = specification.buildsOn.map((id) => ({ dependency: byId.get(id)!, wave: waves.get(id) }));
  return withWave.filter((entry): entry is { dependency: ApprovedSpecification; wave: WaveFold } => entry.dependency.repo !== specification.repo && entry.wave !== undefined);
}

/** The newer of two commits of `repo`: the one the other is an ancestor of; throws when they diverged. */
async function newerCommit(repo: string, first: string, second: string): Promise<string> {
  if (await isAncestor(runCommand, repo, first, second)) return second;
  if (await isAncestor(runCommand, repo, second, first)) return first;
  throw new FactoryError("failed", `${repo}: the dependency commits ${first} and ${second} diverged, neither is newer`);
}

/**
 * The dependencies of `specification`'s new wave: per other repository, the newest of its store's current dependency
 * and the merged commits of the specifications of that repository it builds on (a ready one merged).
 */
async function waveDependencies(planName: string, specification: ApprovedSpecification, byId: Map<string, ApprovedSpecification>, waves: Map<string, WaveFold>): Promise<WaveDependency[]> {
  const commits = new Map<string, string>();
  const merged = crossRepoBuildsOn(specification, byId, waves).map(({ dependency, wave }) => ({ repo: dependency.repo, commit: wave.merge?.to }));
  for (const { repo, commit } of [...(await storeDependencies(storeOf(specification.repo, planName))), ...merged]) {
    // A merged wave without a merge record has no commit to provide.
    if (commit === undefined) continue;
    const known = commits.get(repo);
    commits.set(repo, known === undefined ? commit : await newerCommit(repo, known, commit));
  }
  return [...commits].map(([repo, commit]) => ({ repo, commit }));
}

/** One cross-repo dependency as a bullet of a goal's section: where its checkout is linked, its commit and pushed ref. */
function crossRepoDependencyMarkdown(dependency: ApprovedSpecification, commit: string | undefined, pushed: string): string {
  return [
    `- ${dependency.id}: ${dependency.title}`,
    `  - path: .deps/${basename(dependency.repo)}`,
    `  - repository: ${dependency.repo}`,
    `  - commit: ${commit ?? "none"}`,
    `  - pushed ref: ${pushed}`,
  ].join("\n");
}

/**
 * Pushes `plan`'s central branch at `commit` to its repository's upstream once (`pushPlanCentral`), with that branch's
 * factory.yaml; answers its outcome's line, kept in the plan store so every later goal render reads it instead of pushing
 * again. A refused push is not kept: the next render tries again.
 */
async function pushedPlanCentral(plan: PlanState, commit: string): Promise<string> {
  const kept = join(runDir(plan.plan), "pushes", commit);
  const keptLine = await ifMissing(readFile(kept, "utf8"), null);
  if (keptLine !== null) return keptLine;
  const { config } = await loadTaskFiles(runCommand, plan.repo, plan.branch);
  const pushed = await pushPlanCentral(plan.repo, plan.branch, plan.target, commit, config);
  const isRefused = pushed.error !== null;
  if (!isRefused) await writeAtomic(kept, pushed.line);
  return pushed.line;
}

/**
 * The goal of `specification`'s wave: its markdown, then each specification of another repository it builds on and
 * that has a wave, at its commit among the wave's `dependencies`. The one render of a plan wave's goal, at its
 * declaration and its update.
 */
async function waveGoal(
  planName: string,
  specification: ApprovedSpecification,
  byId: Map<string, ApprovedSpecification>,
  waves: Map<string, WaveFold>,
  dependencies: readonly WaveDependency[],
): Promise<string> {
  const bullets: string[] = [];
  for (const { dependency } of crossRepoBuildsOn(specification, byId, waves)) {
    const commit = dependencies.find((candidate) => candidate.repo === dependency.repo)?.commit;
    // The approval created every store of the plan before any wave.
    const plan = (await readPlanState(storeOf(dependency.repo, planName)))!;
    // A wave declared before dependencies were recorded has no commit for it.
    const pushed = commit === undefined ? "not pushed: no commit" : await pushedPlanCentral(plan, commit);
    bullets.push(crossRepoDependencyMarkdown(dependency, commit, pushed));
  }
  const markdown = specificationMarkdown(specification);
  if (bullets.length === 0) return markdown;
  const intro = "Each is checked out read-only at its path in your directory. A package manager pinning by git URL fetches the same commit from its pushed ref.";
  return [markdown, "### Builds on other repositories", intro, ...bullets, ""].join("\n");
}

/**
 * Each store's architect contracts, its specifications ready to declare; a store whose architect is pending is missing
 * and its architect is started (it runs the approval again after its done turn).
 */
async function architectedStores(planName: string, specifications: ApprovedSpecification[], origin: string | undefined): Promise<Map<string, SpecificationContracts[]>> {
  const contracts = new Map<string, SpecificationContracts[]>();
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    const store = storeOf(repo, planName);
    if (await architectPending(store)) await startArchitect(store, origin ?? null);
    else contracts.set(store, await architectContracts(store));
  }
  return contracts;
}

/** The architect's provides and consumes of a specification, deduped; empty when it named none. */
function specificationContracts(architected: SpecificationContracts[], id: string): string[] {
  const entry = architected.find((candidate) => candidate.specification === id);
  return entry === undefined ? [] : [...new Set([...entry.provides, ...entry.consumes])];
}

/** Whether a builds-on path leads from the specification `fromId` to `toId`, directly or through others of the plan. */
function buildsOnPath(byId: Map<string, ApprovedSpecification>, fromId: string, toId: string): boolean {
  const visited = new Set<string>();
  const reaches = (id: string): boolean => {
    if (id === toId) return true;
    if (visited.has(id)) return false;
    visited.add(id);
    return (byId.get(id)?.buildsOn ?? []).some(reaches);
  };
  return reaches(fromId);
}

/** Tells the supervisor on the new wave `waveId` which specifications with a wave of the same repository `specification` has no builds-on path to or from. */
async function noteUnlinkedSpecifications(planName: string, specification: ApprovedSpecification, unlinked: ApprovedSpecification[], waveId: string): Promise<void> {
  const named = unlinked.map((other) => `${other.id} (${other.title})`).join(", ");
  const title = `${specification.id} of plan ${planName} has no builds-on link to ${unlinked.map((other) => other.id).join(", ")}`;
  const advice = "Their waves may change the same code side by side; a from link orders them when one builds on the other.";
  const rows = [
    { label: "plan", text: planName },
    { label: "repository", text: specification.repo },
    { label: "specification", text: `${specification.id} (${specification.title})` },
    { label: "unlinked", text: named },
  ];
  const noteCard = card("plan", "quiet", title, { rows, text: advice });
  await noteToSupervisor(waveId, `${title} in ${specification.repo}: ${named}. ${advice}`, null, "plan", noteCard);
}

/** Removes the central branch of the wave `tag` when a declaration that was cut off left it without a wave. */
async function removeWavelessBranch(store: string, tag: string): Promise<void> {
  // The approval created every store of the plan before any wave.
  const { repo, branch: planCentralBranch } = (await readPlanState(store))!;
  const branch = waveCentralBranchName(planCentralBranch, tag);
  if (!(await localBranchExists(repo, branch))) return;
  const waves = await listWaves({ repo, scope: "all" });
  if (waves.some(({ fold }) => fold.branch === branch)) return;
  // Cut off before its record was written, the wave has no id.
  await removeLeftover({ kind: "wave", id: "", repo, branch, target: planCentralBranch, worktree: null, rules: RULES.wave });
}

/** Starts a runner for each wave of the plan that recorded nothing since its declaration and has none: its start was cut off. */
async function pokeUntouchedWaves(planName: string, specifications: ApprovedSpecification[], env: RunnerEnv | undefined): Promise<void> {
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    for (const { declaration, events } of await listWaves({ plan: storeOf(repo, planName) })) {
      const isUntouched = events.length === 0 && (await liveWaveRunners(declaration.id)).length === 0;
      if (isUntouched) await pokeWave(declaration.id, env);
    }
  }
}

/**
 * Declares the waves of the specifications that may start; answers the tags declared. A new wave gets a plan note
 * naming the specifications of its repository that have a wave, yet no builds-on path to or from its specification.
 */
async function declareReadyWaves(planName: string, specifications: ApprovedSpecification[], architected: Map<string, SpecificationContracts[]>, context: { origin?: string; env?: RunnerEnv }): Promise<string[]> {
  const waves = await specificationWaves(planName, specifications);
  const byId = new Map(specifications.map((specification) => [specification.id, specification]));
  const withWave = new Set(waves.keys());
  const declared: string[] = [];
  for (const specification of specifications) {
    if (waves.has(specification.id)) continue;
    const store = storeOf(specification.repo, planName);
    const storeContracts = architected.get(store);
    if (storeContracts === undefined) continue;
    if (!specification.buildsOn.every((id) => isDependencyReady(waves.get(id), specification.repo))) continue;
    const after = specification.buildsOn.map((id) => waves.get(id)!).filter((wave) => wave.repo === specification.repo).map((wave) => wave.id);
    const tag = `${planName}/${specification.id}`;
    const dependencies = await waveDependencies(planName, specification, byId, waves);
    const goal = await waveGoal(planName, specification, byId, waves, dependencies);
    // DECISION GATE: Wave thinking level of an approved specification: high, since its orchestrator designs a whole specification
    const contracts = specificationContracts(storeContracts, specification.id);
    const params = { repo: specification.repo, tag, title: specification.title, plan: store, specifications: [specification.id], goal, after, dependencies, thinking: "high" as const, ...(contracts.length > 0 ? { contracts } : {}) };
    await removeWavelessBranch(store, tag);
    const started = await declareWave(params, { cwd: undefined, env: context.env, origin: context.origin }, WAVE_PLAN_STEPS);
    declared.push(tag);
    const isUnlinked = (other: ApprovedSpecification) =>
      other.repo === specification.repo && withWave.has(other.id) && !buildsOnPath(byId, specification.id, other.id) && !buildsOnPath(byId, other.id, specification.id);
    const unlinked = specifications.filter(isUnlinked);
    if (unlinked.length > 0) await noteUnlinkedSpecifications(planName, specification, unlinked, started.wave.id);
    withWave.add(specification.id);
  }
  return declared;
}

/**
 * Gives each specification's wave that still takes a goal its specification's goal and title; answers the tags changed.
 * A wave given the specification after its declaration (`waves.update`) keeps its goal: that link changes no goal.
 */
async function updateSpecificationGoals(planName: string, specifications: ApprovedSpecification[], waves: Map<string, WaveFold>, context: { origin?: string; env?: RunnerEnv }): Promise<string[]> {
  const byId = new Map(specifications.map((specification) => [specification.id, specification]));
  const updated: string[] = [];
  for (const specification of specifications) {
    const wave = waves.get(specification.id);
    if (wave === undefined || !takesGoal(wave.stage)) continue;
    const { declaration } = await readWave(wave.id);
    const isDeclaredForSpecification = declaration.specifications?.includes(specification.id) ?? false;
    if (!isDeclaredForSpecification) continue;
    const goal = await waveGoal(planName, specification, byId, waves, wave.dependencies ?? []);
    const title = specification.title;
    if (wave.goal === goal && wave.title === title) continue;
    await updateWave({ id: wave.id, goal, title }, context.env, WAVE_PLAN_STEPS);
    updated.push(wave.tag);
  }
  return updated;
}

/** What a start of an approved plan did: the tags of the waves `declared` and of those whose goal changed (`updated`), the specifications still without a wave (`waiting`). `waitsFor`: what holds the whole plan back by its links, null when it started or is not approved. */
type PlanStart = { declared: string[]; updated: string[]; waiting: string[]; waitsFor: string | null };

/**
 * Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the
 * waves its specifications may have now, and their changed goals on the waves they have. A plan whose links are not all
 * fulfilled does not start. Idempotent; a repeated call completes a start that was cut off.
 */
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart> {
  const params = { repo: brainstormRepo, plan: planName };
  return startInRelease(await currentFactoryRoot(), "plans.start", params, context, () => startPlanHere(brainstormRepo, planName, context));
}

/** `startApprovedPlan` in this process's release. */
async function startPlanHere(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart> {
  const lock = join(factoryHome(), "locks", `approval-${basename(brainstormRepo)}-${planName}`);
  return withLock(lock, `the plan ${planName} is being started`, Infinity, async () => {
    const brainstorm = findBrainstorm(brainstormRepo);
    if (brainstorm === null) return { declared: [], updated: [], waiting: [], waitsFor: null };
    const { approved, waitsFor } = await claimPlanStart(brainstorm, planName);
    if (approved === null) return { declared: [], updated: [], waiting: [], waitsFor };
    await createMissingStores(brainstorm, planName, approved.specifications, context.origin);
    await pokeUntouchedWaves(planName, approved.specifications, context.env);
    const architected = await architectedStores(planName, approved.specifications, context.origin);
    const declared: string[] = [];
    // A wave declared in one pass lets the specifications building on it follow in the next.
    for (;;) {
      const pass = await declareReadyWaves(planName, approved.specifications, architected, context);
      if (pass.length === 0) break;
      declared.push(...pass);
    }
    const waves = await specificationWaves(planName, approved.specifications);
    const updated = await updateSpecificationGoals(planName, approved.specifications, waves, context);
    const waiting = approved.specifications.filter((specification) => !waves.has(specification.id));
    const repos = new Set(approved.specifications.map((specification) => specification.repo));
    const isEveryStoreArchitected = architected.size === repos.size;
    if (waiting.length > 0 && isEveryStoreArchitected) await noteStuckPlan(planName, approved.specifications, waiting, waves);
    return { declared, updated, waiting: waiting.map((specification) => specification.id), waitsFor: null };
  });
}

/** What a specification without a wave waits for: each dependency not ready, with its repository and its wave's stage. */
function waitedFor(specification: ApprovedSpecification, byId: Map<string, ApprovedSpecification>, waves: Map<string, WaveFold>): string {
  const blocking = specification.buildsOn.filter((id) => !isDependencyReady(waves.get(id), specification.repo));
  const describe = (id: string) => `${id} in ${byId.get(id)!.repo}, ${waves.has(id) ? `its wave ${waves.get(id)!.stage}` : "without a wave"}`;
  return blocking.map(describe).join("; ");
}

/**
 * Notes the supervisor on the plan's most recently ended wave that `waiting` can get no wave, once nothing of the plan
 * runs in any of its stores. The same stuck state is noted once: a note of the same text on that wave suppresses it.
 */
async function noteStuckPlan(planName: string, specifications: ApprovedSpecification[], waiting: ApprovedSpecification[], waves: Map<string, WaveFold>): Promise<void> {
  const planWaves: WaveFile[] = [];
  for (const repo of new Set(specifications.map((specification) => specification.repo))) planWaves.push(...(await listWaves({ repo, plan: storeOf(repo, planName) })));
  if (planWaves.some(({ fold }) => !waveFinal(fold.stage))) return;
  const lastEnded = lastEndedWave(planWaves);
  if (lastEnded === undefined) return;
  const byId = new Map(specifications.map((specification) => [specification.id, specification]));
  const rows = waiting.map((specification) => ({ label: specification.id, text: `waits for ${waitedFor(specification, byId, waves)}` }));
  const title = `the plan ${planName} is stuck: ${waiting.map((specification) => specification.id).join(", ")} can get no wave`;
  const advice = "Nothing of the plan runs: retry or replace what they wait for, or change their builds-on links.";
  const text = `${title}. ${rows.map((row) => `${row.label} ${row.text}`).join(". ")}. ${advice}`;
  const isNoted = lastEnded.events.some((event) => event.kind === "note" && event.by === "plan_failed" && event.text === text);
  if (isNoted) return;
  const noteCard = card("plan", "attention", title, { rows: [{ label: "plan", text: planName }, ...rows], text: advice });
  await noteToSupervisor(lastEnded.fold.id, text, null, "plan_failed", noteCard);
}

/** The plan name a written plan or specification item belongs to; undefined for any other record or a purge. */
export function approvalPlanName(record: string, item: Item | null): string | undefined {
  const isPlanWrite = (record === "plan" || record === "specification") && item !== null;
  return isPlanWrite ? (item.plan_name as string) : undefined;
}

/** One user op of `brainstorm.call`: the item id it names, the seq it was based on, its data and reason. */
type UserBrainstormCall = { op: string; id?: string; based_on_seq?: number; data?: Record<string, unknown>; reason?: string };

/** Whether the call only parks or unparks an idea or a plan, or purges an idea. */
function isOwnerHousekeeping(record: BrainstormRecordName, call: UserBrainstormCall): boolean {
  const changedFields = Object.keys(call.data ?? {});
  const isParkedOnly = changedFields.length === 1 && changedFields[0] === "parked";
  if (record === "idea") return call.op === "purge" || isParkedOnly;
  return record === "plan" && call.op === "edit" && isParkedOnly;
}

/**
 * Runs `purge` on the plan record `id`, `refused` while the plan has started and neither landed nor was cancelled: its
 * waves could then never land. No start of the plan comes between the check and the purge.
 */
function purgePlan(brainstorm: Brainstorm, id: string, purge: () => Promise<Item | null>): Promise<Item | null> {
  return withPlanRecordsLock(brainstorm.repo, async () => {
    const standing = await standingOf(brainstorm, id);
    const isUnfinished = standing?.isStarted === true && (standing.state === "running" || standing.state === "stuck");
    if (!isUnfinished) return purge();
    const why = standing.why === null ? "" : ` (${standing.why})`;
    throw new FactoryError("refused", `${id} has started and is ${standing.state}${why}: it can be deleted once it landed or all its waves are cancelled`);
  });
}

/**
 * `brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification.
 * - `brainstorm` writes as the calling session `context.origin`: an add belongs to it, an edit adopts a record without owner
 * - An edit or purge of a record of another brainstorm session is refused before the write, except parking or unparking
 *   an idea or a plan and purging an idea (`isOwnerHousekeeping`): the owner clears them from any session, and the
 *   record keeps its session
 * - An edit of a specification its wave does not allow (`requireSpecificationEditable`) and the purge of a plan that is
 *   still being built (`purgePlan`) are refused before the write
 * - `started` is null for a plan its links hold back: it stays approved and starts once they are fulfilled
 * - A plan that fails to start after the write keeps the item written; the error says so
 */
export async function performUserCall(
  brainstorm: Brainstorm,
  record: BrainstormRecordName,
  call: UserBrainstormCall,
  context: { origin: string; env?: RunnerEnv },
): Promise<{ item: Item | null; started: PlanStart | null }> {
  const log = brainstorm.log(record);
  const userOps = log.schema(USER_ROLE).ops.filter((userOp): userOp is Exclude<typeof userOp, "list"> => userOp !== "list");
  const userOp = userOps.find((candidate) => candidate === call.op);
  if (!userOp) throw new FactoryError("invalid", `brainstorm.call: the user schema offers no ${call.op} on ${record}`);
  if (userOp !== "add" && call.id === undefined) throw new FactoryError("invalid", `brainstorm.call: ${userOp} needs an id`);
  if (userOp === "edit" && call.based_on_seq === undefined) throw new FactoryError("invalid", "brainstorm.call: edit needs based_on_seq");
  const data = { ...call.data, id: call.id, based_on_seq: call.based_on_seq, reason: call.reason };
  if (userOp !== "add") {
    const owners = sessionsOf(await log.get(call.id as string));
    const isOtherSessionRecord = owners.length > 0 && !owners.includes(context.origin);
    if (isOtherSessionRecord && !isOwnerHousekeeping(record, call)) throw new FactoryError("refused", `brainstorm.call: ${call.id} belongs to another brainstorm session`);
  }
  if (record === "specification" && userOp === "edit") await requireSpecificationEditable(brainstorm, call.id as string, call.data);
  const perform = () => log.perform(USER_ROLE, userOp, data, USER_ROLE);
  const isPlanPurge = record === "plan" && userOp === "purge";
  const item = isPlanPurge ? await purgePlan(brainstorm, call.id as string, perform) : await perform();
  const planName = approvalPlanName(record, item);
  if (planName === undefined) return { item, started: null };
  try {
    const start = await startApprovedPlan(brainstorm.repo, planName, context);
    return { item, started: start.waitsFor === null ? start : null };
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    throw new FactoryError(error.code, `brainstorm.call: ${item!.id} was written, but the plan ${planName} did not start: ${error.message}`);
  }
}
