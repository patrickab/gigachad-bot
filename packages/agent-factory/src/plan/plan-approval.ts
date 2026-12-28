/**
 * The approval of a plan's specifications: `startApprovedPlan` (idempotent) gives an approved plan a store per
 * repository, a wave per specification, queued behind the waves its links name, and changed goals to waves that still take
 * one; an edit of a specification whose wave reviews, merges or merged is refused, except of its links until its plan
 * landed, and so is moving one with a wave to another plan (`requireSpecificationEditable`); a started plan is deleted only once it landed, was cancelled
 * (`purgePlan`) or was stopped (`stopPlan`), which makes it an unapproved plan again.
 * What refuses a start is `plan-startable.ts`. No plan waits for another; its waves wait for the upstreams of their goals
 * (`wave-links.ts`), of any plan.
 * - A plan belongs to the session its record names first, whoever approves it: its store, architect and new waves report
 *   there (`settleOwner`)
 * - Links between plans written before links named goals become links of goals before any start (`plan-links.ts`)
 * - A plan starts by naming its stores in its record (`claimPlanStart`), under the lock that writes of approvals and names
 *   take, before anything of the start exists: a call that finds a claimed store, a wave's central branch or its runner
 *   missing or half made completes it
 * - The branch the plan lands on in the brainstorm's repository was stored with the approval; the claim stores the one
 *   checked out for a plan approved without it, so that a start cut off after the claim goes on with the same branch
 * - Run after each brainstorm write of a plan or specification (`brainstorm.call` through `performUserCall`, the
 *   brainstorm session), after an architect's done turn (`architect-runner.ts`), after a landing (`plan-landing.ts`) and
 *   after every final plan wave (the wave runner's plan stage, `landFinishedPlan` in `plan-stage.ts`)
 * - It runs whole in the current release, as `plans.start` there when this process runs another one (`startInRelease`,
 *   contract release-starts): the waves it declares keep the dependencies `waves.start` has no param for
 * - Each wave is recorded under that lock too, after a look that its goal is still in the plan with the links the start
 *   read (`requireGoalUnchanged`): the holder of the lock may move a goal without a started wave
 * - A store whose architect is pending gets no wave yet: its architect starts and runs the approval again
 * - A specification that links to one of another repository gets its wave once that one's merged into its plan's central
 *   branch, also when it links to it only through goals of its own repository that have no wave yet: it gets that repository's commit as a dependency (`waveDependencies` in
 *   `plan-startable.ts`, contract dependency-checkouts), fixed at declaration
 * - Its goal names each dependency's `.deps/` path, commit and pushed ref (`waveGoal`), rendered from the wave's fixed
 *   dependencies alike at declaration and update so an unchanged plan updates none; the central branch of the
 *   dependency's plan is pushed to its repository's upstream once per commit, a refused push again by the next run
 *   (`pushedPlanCentral`)
 * - A wave serves the specifications its fold names (`waves.update` may have changed them); its goal follows only those
 *   it was declared for
 * - A plan with specifications that get no wave behind a cancelled one, and nothing running, notes the supervisor once per stuck
 *   state on its most recently ended wave (`noteStuckPlan`)
 * - A store it creates records its spec inputs (contract run-facts `PlanSpecInputs`); a failure to measure them is a
 *   tool failure of the factory, never a failed approval
 */
import { readFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { EngineError, type SessionId } from "harness-bridge";
import type { Item } from "memory-store";
import { noteStates } from "memory-store/repo-map";
import { card } from "../base/card.ts";
import { connectEngine } from "../base/engine.ts";
import { git, nulList } from "../base/git.ts";
import { withLock } from "../base/lock.ts";
import { stopJob } from "../base/job.ts";
import { runCommand } from "../base/run.ts";
import type { MapCoverage } from "../answers.ts";
import { appendToolFailure, recordRunFact } from "../base/run-facts.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { factoryHome } from "../base/home.ts";
import { loadTaskFiles } from "../base/config.ts";
import { attemptUndo, errorText, FactoryError, ifMissing, writeAtomic } from "../base/util.ts";
import type { BrainstormRecordName, PlanState, SpecificationContracts, WaveDependency, WaveStage } from "../answers.ts";
import { removeLeftover, RULES } from "../central-worktree/central.ts";
import { pushPlanCentral } from "../task/land-hook.ts";
import { localBranchExists, type RunnerEnv } from "../task/launch.ts";
import { waveClosed, waveFinal, type WaveFile, type WaveFold } from "../wave/wave-record.ts";
import { appendWaveEvents, listWaves, liveWaveRunners, noteToSupervisor, pokeWave, readWave } from "../wave/wave-store.ts";
import { cancelWave } from "../wave/wave-cancel.ts";
import { declareWave, waveCentralBranchName } from "../wave/wave-declare.ts";
import type { WaveUpstream } from "../wave/wave-links.ts";
import { updateWave } from "../wave/wave-update.ts";
import { goalLinksOf } from "../wave-graph/goal-links.ts";
import { upstreamText } from "../wave-graph/upstreams.ts";
import { readSupervisorBinding } from "../agents/tool-server.ts";
import { architectContracts, architectJob, architectPending, startArchitect } from "./architect.ts";
import { findBrainstorm, lookBrainstorm, sessionsOf, stoppedStores, withPlanRecordsLock, type Brainstorm } from "./brainstorm.ts";
import { tellDroppedPlanLinks, turnPlanLinks } from "./plan-links.ts";
import { supervisorOf } from "./plan-supervisors.ts";
import { hasEverLanded, planStandings, planStoreWaves, type PlanStanding } from "./plan-standing.ts";
import { approvedSpecifications, elsewhereWithWave, goalUpstreams, holdingDeclaration, requireStartable, type GoalUpstreams, storeOf, storeTarget, waveDependencies, type ApprovedPlan, type ApprovedSpecification } from "./plan-startable.ts";
import { readPlanState, runDir } from "./plan-state.ts";
import { createPlanStore, landingLockPath, lastEndedWave, specificationMarkdown, specificationRepo, unfinishedLanding, wavePlanSteps, WAVE_PLAN_STEPS } from "./plan-store.ts";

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

/**
 * Claims the start of the approved plan `planName`: names a store per repository of its specifications in its record,
 * which marks it as started, and the target it lacks, before any of them exists; every refusal comes before the claim.
 * Links between plans become links of goals first. Answers the claimed plan, null when it is not approved.
 */
function claimPlanStart(brainstorm: Brainstorm, planName: string): Promise<ApprovedPlan | null> {
  return withPlanRecordsLock(brainstorm.repo, async () => {
    await turnPlanLinks(brainstorm);
    const approved = await approvedSpecifications(brainstorm, planName);
    if (approved === null) return null;
    await requireStartable(planName, approved);
    const { plan, specifications } = approved;
    const claimedStores = plan.factory_plans as string[];
    const repos = [...new Set(specifications.map((specification) => specification.repo))];
    const unclaimedRepos = repos.filter((repo) => !claimedStores.includes(storeOf(repo, planName)));
    const resumedStores = stoppedStores(plan);
    for (const store of resumedStores) await releaseCancelledGoals(store);
    const newStores = new Set([...resumedStores, ...unclaimedRepos.map((repo) => storeOf(repo, planName))]);
    const claim = {
      ...(newStores.size > 0 ? { factory_plans: [...claimedStores, ...newStores], stopped_plans: [] } : {}),
      ...((await lacksTarget(approved, planName)) ? { target: await storeTarget(approved, brainstorm.repo) } : {}),
    };
    if (Object.keys(claim).length === 0) return approved;
    const reason = newStores.size > 0 ? `the approval starts ${[...newStores].join(", ")}` : "the start goes on";
    const claimedPlan = await brainstorm.logs.plan.edit(plan.id, claim, "factory", plan.seq, reason);
    return { ...approved, plan: claimedPlan };
  });
}

/** Lets the goals of the store's cancelled waves get new waves: a cancelled wave else stays the wave of its goals. */
async function releaseCancelledGoals(store: string): Promise<void> {
  for (const { fold } of await listWaves({ plan: store })) {
    const holdsGoals = fold.stage === "cancelled" && (fold.specifications ?? []).length > 0;
    if (holdsGoals) await appendWaveEvents(fold.id, () => [{ kind: "update", specifications: [] }]);
  }
}

/** Whether the plan has yet to get its store in the brainstorm's repository and stores no target for it. */
async function lacksTarget({ brainstormRepo, plan, specifications }: ApprovedPlan, planName: string): Promise<boolean> {
  const isBuiltThere = specifications.some((specification) => specification.repo === brainstormRepo);
  if (plan.target || !isBuiltThere) return false;
  return (await readPlanState(storeOf(brainstormRepo, planName))) === null;
}

/** Creates the claimed plan stores that do not exist yet; a created store records its spec inputs. */
async function createMissingStores(approved: ApprovedPlan, planName: string, origin: string | undefined): Promise<void> {
  const { brainstormRepo, specifications } = approved;
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    const store = storeOf(repo, planName);
    if ((await readPlanState(store)) !== null) continue;
    await createPlanStore(repo, planName, brainstormRepo, origin, await storeTarget(approved, repo));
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

/** Whether the work of the plan `planName` landed in every repository; false again once a later wave reopened it. */
async function hasPlanLanded(brainstorm: Brainstorm, planName: string): Promise<boolean> {
  const plans = await brainstorm.logs.plan.query((plan) => plan.plan_name === planName);
  const standings = await Promise.all(plans.map((plan) => standingOf(brainstorm, plan.id)));
  return standings.some((standing) => standing?.state === "done");
}

/**
 * Throws `refused` when `changes` may not be written to the specification `id`:
 * - They set its links (`after`) although its plan landed; before that, links alone are taken whatever stage its wave is in
 * - Its wave takes no new goal any more (reviewing, merging, merged), or they move it to another plan although it has a
 *   wave: `applyGraph` alone holds the locks that move one with an unstarted wave. A cancelled wave refuses nothing
 */
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string, changes: Record<string, unknown> | undefined): Promise<void> {
  const item = (await brainstorm.logs.specification.state()).find((candidate) => candidate.id === id);
  if (item === undefined) return;
  const planName = item.plan_name as string;
  const changedFields = Object.keys(changes ?? {});
  const setsLinks = changedFields.includes("after");
  if (setsLinks && (await hasPlanLanded(brainstorm, planName))) throw new FactoryError("refused", `${id}'s plan ${planName} has landed: its links can no longer change`);
  if (setsLinks && changedFields.length === 1) return;
  // A repository that does not resolve has no wave, and an edit must stay possible to correct it.
  const repo = await specificationRepo(brainstorm, item).catch(() => null);
  if (repo === null) return;
  const wave = (await storeWaves(repo, storeOf(repo, planName))).get(id);
  if (wave === undefined || wave.stage === "cancelled") return;
  const isMoved = changes?.plan_name !== undefined && changes.plan_name !== planName;
  if (isMoved) {
    const wayOut = wave.started ? "cancel that wave first, or add a new specification to the other plan" : "that wave has not started, so move the goal with graph.apply, which replaces its wave";
    throw new FactoryError("refused", `${id} has the wave ${wave.tag} (${wave.stage}) and stays in the plan ${planName}: ${wayOut}`);
  }
  if (takesGoal(wave.stage)) return;
  throw new FactoryError("refused", `${id}'s wave ${wave.tag} is ${wave.stage} and takes no new goal: add a new specification for the change`);
}

/** What each specification of the started plan waits for, by its id. */
async function specificationUpstreams(planName: string, { specifications, goalLinks }: ApprovedPlan): Promise<Map<string, GoalUpstreams>> {
  const upstreams = new Map<string, GoalUpstreams>();
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    // The approval created every store of the plan before any wave.
    const store = (await readPlanState(storeOf(repo, planName)))!;
    const ownIds = specifications.filter((specification) => specification.repo === repo).map((specification) => specification.id);
    for (const [id, found] of await goalUpstreams(store, ownIds, goalLinks)) upstreams.set(id, found);
  }
  return upstreams;
}

/** One cross-repo dependency as a bullet of a goal's section: where its checkout is linked, its commit and pushed ref. */
function crossRepoDependencyMarkdown(dependency: { id: string; title: string | undefined; repo: string }, commit: string | undefined, pushed: string): string {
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
 * The goal of `specification`'s wave: its markdown, then each upstream it links to in another repository that has a wave,
 * at its commit among the wave's `dependencies`. The one render of a plan wave's goal, at its declaration and its update.
 */
async function waveGoal(
  specification: ApprovedSpecification,
  goalTitles: ApprovedPlan["goalTitles"],
  { linked }: GoalUpstreams,
  dependencies: readonly WaveDependency[],
): Promise<string> {
  const bullets: string[] = [];
  for (const { link, wave } of elsewhereWithWave(linked)) {
    const commit = dependencies.find((candidate) => candidate.repo === wave.repo)?.commit;
    // A wave that serves a goal belongs to a started plan.
    const plan = (await readPlanState(wave.plan!))!;
    // A wave declared before dependencies were recorded has no commit for it.
    const pushed = commit === undefined ? "not pushed: no commit" : await pushedPlanCentral(plan, commit);
    bullets.push(crossRepoDependencyMarkdown({ id: link.id, title: goalTitles.get(link.id), repo: wave.repo }, commit, pushed));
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
  const advice = "Their waves may change the same code side by side; a link in a specification's after orders them when one builds on the other.";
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

/** The goal left the plan or got other links since the start read it. */
class GoalChanged extends FactoryError {
  constructor(goalId: string, planName: string) {
    super("refused", `${goalId} left the plan ${planName} or its links changed while the plan was started`);
  }
}

/** Throws `GoalChanged` unless `specification` is still in the plan with the links the start read. */
async function requireGoalUnchanged(brainstorm: Brainstorm, planName: string, specification: ApprovedSpecification): Promise<void> {
  const goals = await brainstorm.logs.specification.state();
  const goal = goals.find((candidate) => candidate.id === specification.id);
  const linkedIds = (links: ApprovedSpecification["links"]) => links.map((link) => link.id);
  const isUnchanged = goal?.plan_name === planName && Bun.deepEquals(linkedIds(goalLinksOf(goal, goals)), linkedIds(specification.links));
  if (!isUnchanged) throw new GoalChanged(specification.id, planName);
}

/**
 * Declares a wave for every specification without one, queued when it has a link, but where an upstream in another
 * repository, its own or that of a goal without a wave it builds on, has not merged or the store's architect is pending;
 * answers the tags declared. A goal that left the plan or got other links since `approved` was read is left out: the next
 * start declares it. A new wave gets a plan note naming the specifications of its repository that have a wave, yet no
 * builds-on path to or from its specification; the plan's first wave also one on the plan links that were dropped.
 */
async function declareWaves(brainstorm: Brainstorm, planName: string, approved: ApprovedPlan, upstreams: ReadonlyMap<string, GoalUpstreams>, architected: Map<string, SpecificationContracts[]>, context: { origin?: string; env?: RunnerEnv }): Promise<string[]> {
  const { specifications, goalTitles, plan } = approved;
  const waves = await specificationWaves(planName, specifications);
  const byId = new Map(specifications.map((specification) => [specification.id, specification]));
  const withWave = new Set(waves.keys());
  const declared: string[] = [];
  for (const specification of specifications) {
    if (waves.has(specification.id)) continue;
    const store = storeOf(specification.repo, planName);
    const storeContracts = architected.get(store);
    if (storeContracts === undefined) continue;
    const ownUpstreams = upstreams.get(specification.id)!;
    if (holdingDeclaration(ownUpstreams).length > 0) continue;
    const tag = `${planName}/${specification.id}`;
    const dependencies = await waveDependencies(store, [ownUpstreams]);
    const goal = await waveGoal(specification, goalTitles, ownUpstreams, dependencies);
    // DECISION GATE: Wave thinking level of an approved specification: high, since its orchestrator designs a whole specification
    const contracts = specificationContracts(storeContracts, specification.id);
    const params = { repo: specification.repo, tag, title: specification.title, plan: store, specifications: [specification.id], goal, dependencies, thinking: "high" as const, ...(contracts.length > 0 ? { contracts } : {}) };
    await removeWavelessBranch(store, tag);
    const planSteps = wavePlanSteps(() => requireGoalUnchanged(brainstorm, planName, specification));
    const started = await declareWave(params, { cwd: undefined, env: context.env, origin: context.origin }, planSteps).catch((error: unknown) => {
      if (error instanceof GoalChanged) return null;
      throw error;
    });
    if (started === null) continue;
    declared.push(tag);
    if (withWave.size === 0) await tellDroppedPlanLinks(brainstorm, plan.id, started.wave.id);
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
async function updateSpecificationGoals({ specifications, goalTitles }: ApprovedPlan, upstreams: ReadonlyMap<string, GoalUpstreams>, waves: Map<string, WaveFold>, context: { origin?: string; env?: RunnerEnv }): Promise<string[]> {
  const updated: string[] = [];
  for (const specification of specifications) {
    const wave = waves.get(specification.id);
    if (wave === undefined || !takesGoal(wave.stage)) continue;
    const { declaration } = await readWave(wave.id);
    const isDeclaredForSpecification = declaration.specifications?.includes(specification.id) ?? false;
    if (!isDeclaredForSpecification) continue;
    const goal = await waveGoal(specification, goalTitles, upstreams.get(specification.id)!, wave.dependencies ?? []);
    const title = specification.title;
    if (wave.goal === goal && wave.title === title) continue;
    await updateWave({ id: wave.id, goal, title }, context.env, WAVE_PLAN_STEPS);
    updated.push(wave.tag);
  }
  return updated;
}

/**
 * What a start of an approved plan did: the tags of the waves `declared` and of those whose goal changed (`updated`),
 * the specifications still without a wave (`waiting`).
 */
type PlanStart = { declared: string[]; updated: string[]; waiting: string[] };

/**
 * Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the
 * waves its specifications may have now, and their changed goals on the waves they have. Idempotent; a repeated call
 * completes a start that was cut off.
 */
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart> {
  const params = { repo: brainstormRepo, plan: planName };
  return startInRelease(await currentFactoryRoot(), "plans.start", params, context, () => startPlanHere(brainstormRepo, planName, context));
}

/** What the engine says of `session`; `unknown` when it cannot tell, which moves no plan. */
async function sessionState(session: string): Promise<"exists" | "gone" | "unknown"> {
  const engine = await connectEngine(() => {});
  if (engine === null) return "unknown";
  // The engine knows a moved thread only by the id its binding names
  const engineSession = (await readSupervisorBinding(session))?.engineSession ?? session;
  try {
    await engine.getSession(engineSession as SessionId);
    return "exists";
  } catch (error) {
    return error instanceof EngineError && error.code === "not_found" ? "gone" : "unknown";
  }
}

/** Names `session` first in the record of the plan `planId`, which makes it the plan's supervisor. */
function handOver(brainstorm: Brainstorm, planId: string, session: string): Promise<void> {
  return withPlanRecordsLock(brainstorm.repo, async () => {
    const plan = (await brainstorm.logs.plan.get(planId))!;
    const others = sessionsOf(plan).filter((other) => other !== session);
    await brainstorm.logs.plan.edit(planId, { sessions: [session, ...others] }, "factory", plan.seq, "the session it belonged to is gone");
  });
}

/**
 * The session the plan's new waves report to: its supervisor, also when an older start gave its store another one.
 * `caller` takes the plan over once the supervisor is gone; an automatic start may name a gone session itself, or none.
 */
async function settleOwner(brainstorm: Brainstorm, { plan }: ApprovedPlan, caller: string | undefined): Promise<string | undefined> {
  const supervisor = supervisorOf(plan) ?? (await storedOrigin(plan));
  if (supervisor === undefined || caller === undefined) return supervisor ?? caller;
  const isOrphaned = supervisor !== caller && (await sessionState(supervisor)) === "gone";
  if (!isOrphaned || (await sessionState(caller)) !== "exists") return supervisor;
  await handOver(brainstorm, plan.id, caller);
  return caller;
}

/** The session the plan's stores were started for, the only trace of one in a plan whose record names no session. */
async function storedOrigin(plan: Item): Promise<string | undefined> {
  const stores = await Promise.all((plan.factory_plans as string[]).map(readPlanState));
  return stores.find((store) => store?.origin)?.origin ?? undefined;
}

/** `startApprovedPlan` in this process's release. */
async function startPlanHere(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart> {
  return withLock(approvalLockPath(brainstormRepo, planName), `the plan ${planName} is being started`, Infinity, async () => {
    const brainstorm = findBrainstorm(brainstormRepo);
    if (brainstorm === null) return { declared: [], updated: [], waiting: [] };
    const approved = await claimPlanStart(brainstorm, planName);
    if (approved === null) return { declared: [], updated: [], waiting: [] };
    const origin = await settleOwner(brainstorm, approved, context.origin);
    await createMissingStores(approved, planName, origin);
    await pokeUntouchedWaves(planName, approved.specifications, context.env);
    const architected = await architectedStores(planName, approved.specifications, origin);
    const upstreams = await specificationUpstreams(planName, approved);
    const declared = await declareWaves(brainstorm, planName, approved, upstreams, architected, { ...context, origin });
    const waves = await specificationWaves(planName, approved.specifications);
    const updated = await updateSpecificationGoals(approved, upstreams, waves, context);
    const waiting = approved.specifications.filter((specification) => !waves.has(specification.id));
    const repos = new Set(approved.specifications.map((specification) => specification.repo));
    const isEveryStoreArchitected = architected.size === repos.size;
    if (waiting.length > 0 && isEveryStoreArchitected) await noteStuckPlan(planName, approved.specifications, waiting, upstreams);
    return { declared, updated, waiting: waiting.map((specification) => specification.id) };
  });
}

/** What keeps a specification from getting a wave: each upstream not merged, with its wave's repository. */
function waitedFor(upstreams: GoalUpstreams): string {
  const describe = (upstream: WaveUpstream) => `${upstream.link.id} (${upstreamText(upstream)}${upstream.wave === null ? "" : `; repository ${upstream.wave.repo}`})`;
  return holdingDeclaration(upstreams).map(describe).join("; ");
}

/**
 * Notes the supervisor on the plan's most recently ended wave that `waiting` can get no wave because an upstream was
 * cancelled, once nothing of the plan runs in any of its stores. The same stuck state is noted once: a note of the same
 * text on that wave suppresses it.
 */
async function noteStuckPlan(planName: string, specifications: ApprovedSpecification[], waiting: ApprovedSpecification[], upstreams: ReadonlyMap<string, GoalUpstreams>): Promise<void> {
  const isBehindCancelledWave = waiting.some(({ id }) => holdingDeclaration(upstreams.get(id)!).some((upstream) => upstream.state === "cancelled"));
  if (!isBehindCancelledWave) return;
  const planWaves: WaveFile[] = [];
  for (const repo of new Set(specifications.map((specification) => specification.repo))) planWaves.push(...(await listWaves({ repo, plan: storeOf(repo, planName) })));
  if (planWaves.some(({ fold }) => !waveFinal(fold.stage))) return;
  const lastEnded = lastEndedWave(planWaves);
  if (lastEnded === undefined) return;
  const rows = waiting.map((specification) => ({ label: specification.id, text: `waits for ${waitedFor(upstreams.get(specification.id)!)}` }));
  const title = `the plan ${planName} is stuck: ${waiting.map((specification) => specification.id).join(", ")} can get no wave`;
  const advice = "Nothing of the plan runs: retry or replace what they wait for, or change their links.";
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

/** Whether the call only parks, unparks or purges an idea or a plan. */
function isOwnerHousekeeping(record: BrainstormRecordName, call: UserBrainstormCall): boolean {
  const changedFields = Object.keys(call.data ?? {});
  const isParkedOnly = changedFields.length === 1 && changedFields[0] === "parked";
  return (record === "idea" || record === "plan") && (call.op === "purge" || isParkedOnly);
}

/**
 * Runs `purge` on the plan record `id`, `refused` while the plan has started and neither landed nor was cancelled: its
 * waves could then never land. No start of the plan comes between the check and the purge.
 * Its specifications go with it, except those a goal of another plan links to: that goal would wait for a deleted one.
 */
function purgePlan(brainstorm: Brainstorm, id: string, purge: () => Promise<Item | null>): Promise<Item | null> {
  return withPlanRecordsLock(brainstorm.repo, async () => {
    const standing = await standingOf(brainstorm, id);
    const isUnfinished = standing?.isStarted === true && standing.state !== "done" && standing.state !== "cancelled";
    if (!isUnfinished) {
      const planName = (await brainstorm.logs.plan.get(id))?.plan_name;
      const purged = await purge();
      await purgeSpecifications(brainstorm, planName);
      return purged;
    }
    const why = standing.why === null ? "" : ` (${standing.why})`;
    throw new FactoryError("refused", `${id} has started and is ${standing.state}${why}: stop it first`);
  });
}

/** Deletes the specifications under `planName` that no other plan needs, unless another plan record has the name too. */
async function purgeSpecifications({ logs }: Brainstorm, planName: unknown): Promise<void> {
  if ((await logs.plan.state()).some((plan) => plan.plan_name === planName)) return;
  const goals = await logs.specification.state();
  const others = goals.filter((goal) => goal.plan_name !== planName);
  const linkedIds = new Set(others.flatMap((goal) => goalLinksOf(goal, goals).map((link) => link.id)));
  for (const goal of goals) {
    if (goal.plan_name === planName && !linkedIds.has(goal.id)) await logs.specification.purge(goal.id, USER_ROLE, "its plan was deleted");
  }
}

/** The lock one start or stop of the plan holds. */
const approvalLockPath = (brainstormRepo: string, planName: string) => join(factoryHome(), "locks", `approval-${basename(brainstormRepo)}-${planName}`);

/** Runs `act` while none of `stores` lands; `busy` when one does. */
function withoutLanding(stores: readonly string[], act: () => Promise<void>): Promise<void> {
  const [store, ...others] = stores;
  if (store === undefined) return act();
  return withLock(landingLockPath(store), `the plan ${store} is landing right now and can no longer be stopped`, 0, () => withoutLanding(others, act));
}

/** Cancels every open wave of `stores`; answers their tags, and into `failures` what a clean-up left behind. */
async function cancelOpenWaves(stores: readonly string[], env: RunnerEnv | undefined, failures: string[]): Promise<string[]> {
  const waves = (await Promise.all(stores.map((store) => listWaves({ plan: store })))).flat();
  const open = waves.filter(({ fold }) => !waveFinal(fold.stage));
  for (const { fold } of open) await attemptUndo(failures, fold.tag, () => cancelWave(fold.id, env));
  return open.map(({ fold }) => fold.tag);
}

/**
 * Stops the started plan `planId`: its open waves are cancelled and it is an unapproved plan again (`plans.stop`).
 * - Merged waves and every branch stay; the next approval goes on from them, with new waves for the other goals
 * - A plan that landed before and was reopened stays landed: only its open waves are cancelled
 * - Refused while the plan has not started or has landed, `busy` while it is landing
 */
export async function stopPlan(brainstorm: Brainstorm, planId: string, env: RunnerEnv | undefined): Promise<{ cancelled: string[] }> {
  const planName = String((await brainstorm.logs.plan.get(planId))?.plan_name);
  const lock = approvalLockPath(brainstorm.repo, planName);
  return withLock(lock, `the plan ${planName} is being started`, Infinity, async () => {
    const standing = await standingOf(brainstorm, planId);
    if (standing === undefined) throw new FactoryError("not_found", `plans.stop: ${planId} is no plan of this brainstorm`);
    if (!standing.isStarted || standing.state === "done") throw new FactoryError("refused", `plans.stop: ${planId} is ${standing.state}: only a plan being built can be stopped`);
    const plan = (await brainstorm.logs.plan.get(planId))!;
    const stores = plan.factory_plans as string[];
    const specifications = (await brainstorm.logs.specification.state()).filter((goal) => goal.plan_name === planName);
    const staysLanded = await hasEverLanded(brainstorm, plan, specifications);
    const failures: string[] = [];
    const cancelled: string[] = [];
    await withoutLanding(stores, async () => {
      await requireNoUnfinishedLanding(stores);
      for (const store of stores) await attemptUndo(failures, `the architect of ${store}`, () => stopJob(architectJob, store));
      cancelled.push(...(await cancelOpenWaves(stores, env, failures)));
      if (staysLanded) return;
      const current = (await brainstorm.logs.plan.get(planId))!;
      await brainstorm.logs.plan.edit(planId, { approved: "no", factory_plans: [], stopped_plans: stores }, "factory", current.seq, "stopped by the owner");
      // A sync may have declared a fix wave since the waves were read.
      cancelled.push(...(await cancelOpenWaves(stores, env, failures)));
    });
    if (failures.length > 0) throw new FactoryError("failed", `the plan ${planName} is stopped, but cleaning up failed: ${failures.join("; ")}`);
    return { cancelled };
  });
}

/** Throws `refused` when a landing of one of `stores` was cut off after it moved the target. */
async function requireNoUnfinishedLanding(stores: readonly string[]): Promise<void> {
  for (const store of stores) {
    const state = await readPlanState(store);
    const isUnfinished = state !== null && (await unfinishedLanding(state)) !== null;
    if (isUnfinished) throw new FactoryError("refused", `plans.stop: ${store} has moved its target already and finishes its landing by itself`);
  }
}

/**
 * `brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification.
 * - `brainstorm` writes as the calling session `context.origin`: an add belongs to it, an edit adopts a record without owner
 * - An edit or purge of a record of another brainstorm session is refused before the write, except parking or unparking
 *   an idea or a plan and purging an idea (`isOwnerHousekeeping`): the owner clears them from any session, and the
 *   record keeps its session
 * - An edit of a specification its wave does not allow (`requireSpecificationEditable`) and the purge of a plan that is
 *   still being built (`purgePlan`) are refused before the write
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
    return { item, started: await startApprovedPlan(brainstorm.repo, planName, context) };
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    throw new FactoryError(error.code, `brainstorm.call: ${item!.id} was written, but the plan ${planName} did not start: ${error.message}`);
  }
}
