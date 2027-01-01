/**
 * A plan's store: its memory store with its central branch and worktree, its specifications and its sync with its
 * target. Its identity lives in the store's plan log and fold (`plan-state.ts`); nothing lives in the factory home.
 * Its landing is `plan-landing.ts`, the approval of its specifications `plan-approval.ts`.
 * - `syncPlanCentral` brings the plan's target into its central branch for `waves.start` and `waves.retry`, before they
 *   prove or retry anything on it. The landing calls `syncCentral` itself: it makes a fix wave of worktree changes that
 *   do not apply, which `syncPlanCentral` throws
 * - A conflict with the target stops the start or retry of a wave only while no fix wave works on one (`conflictStop`):
 *   the plan's waves go on meanwhile, the fix wave itself among them
 * - The approval claims a store in the plan record before `createPlanStore` makes it (`requireStartable` in
 *   `plan-startable.ts` first refuses a foreign store or branch): what lies there without a plan log is then the rest of
 *   a creation that was cut off, and is replaced
 */
import { basename, join } from "node:path";
import type { Item } from "memory-store";
import { findBrainstorm, requireBrainstorm, stoppedStores, storesOfPlan, withPlanRecordsLock, type Brainstorm } from "./brainstorm.ts";
import { appendPlanEvent, lastLandingCovers, readLandingIntent, readPlanState, type LandingIntent } from "./plan-state.ts";
import { checkedOutBranch, isAncestor, primaryCheckout } from "../base/git.ts";
import { LANDED_HISTORY_MERGE, runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { create } from "../base/store.ts";
import { FactoryError, unlessRemoved } from "../base/util.ts";
import type { PlanSpecification, PlanState, WaveDeclaration } from "../answers.ts";
import { forkCentral, removeLeftover, RULES, syncCentral, syncMoveError, tipOf, type CentralBranch } from "../central-worktree/central.ts";
import { requireTarget } from "../task/launch.ts";
import { linkedOrder } from "../wave-graph/goal-links.ts";
import { isOpenWave, waveFinal, type OpenOrEndedWave, type WaveConflict, type WaveFile, type WaveFold } from "../wave/wave-record.ts";
import { listWaves, planNameOf, waveMerges } from "../wave/wave-store.ts";
import type { WavePlanSteps } from "../wave/wave-declare.ts";
import type { RetryPlanSteps } from "../wave/wave-retry.ts";

/** The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it. */
export function planNamesByStore(planRecords: readonly Item[]): Map<string, string> {
  const planNames = new Map<string, string>();
  for (const record of planRecords) {
    for (const store of storesOfPlan(record)) if (!planNames.has(store)) planNames.set(store, String(record.plan_name));
  }
  return planNames;
}

/** Whether the store's plan was stopped or its record deleted: nothing of it lands or is synced. */
export async function isPlanSetAside({ plan, brainstormRepo }: PlanState): Promise<boolean> {
  const brainstorm = findBrainstorm(brainstormRepo);
  if (brainstorm === null) return false;
  const record = (await brainstorm.logs.plan.state()).find((item) => item.plan_name === planNameOf(plan));
  return record === undefined || stoppedStores(record).includes(plan);
}

/** The plan record of `plan` in the brainstorm of `plan.brainstormRepo`. */
export async function planRecordOf(plan: PlanState): Promise<{ brainstorm: Brainstorm; record: Item }> {
  const brainstorm = requireBrainstorm(plan.brainstormRepo);
  const planName = planNameOf(plan.plan);
  const record = (await brainstorm.logs.plan.state()).find((item) => item.plan_name === planName);
  if (record === undefined) throw new FactoryError("not_found", `the brainstorm of ${plan.brainstormRepo} has no plan record ${planName}`);
  return { brainstorm, record };
}

/** The plan record of the plan store `store` and its brainstorm; null when the store is no plan or has no record. */
export async function storePlanRecord(store: string): Promise<{ brainstorm: Brainstorm; record: Item } | null> {
  const plan = await readPlanState(store);
  return plan === null ? null : unlessRemoved(planRecordOf(plan));
}

/** The primary checkout of a specification item's repository; its `""` names the brainstorm's own. */
export async function specificationRepo(brainstorm: Brainstorm, item: Item): Promise<string> {
  const repo = item.repo as string;
  return primaryRepo(repo === "" ? brainstorm.repo : repo).catch(() => {
    throw new FactoryError("invalid", `the repository ${repo} of ${item.id} is no git repository`);
  });
}

/** The primary checkout of the repository the absolute path `repo` is in. */
export async function primaryRepo(repo: string): Promise<string> {
  return (await primaryCheckout(runCommand, repo)).primary;
}

/** The specification item of `brainstorm` as a `PlanSpecification`. */
export async function planSpecificationOf(brainstorm: Brainstorm, item: Item): Promise<PlanSpecification> {
  const { id, title, today, requirements, constraints, from } = item as Item & Omit<PlanSpecification, "repo">;
  return { id, title, repo: await specificationRepo(brainstorm, item), today, requirements, constraints, from };
}

async function requirePlanState(plan: string): Promise<PlanState> {
  const state = await readPlanState(plan);
  if (state === null) throw new FactoryError("not_found", `${plan} is no plan store; give the plan store <repo dir>/<plan name>`);
  return state;
}

/** The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan record. */
export async function planSpecifications(plan: string): Promise<PlanSpecification[]> {
  const state = await requirePlanState(plan);
  const { brainstorm, record } = await planRecordOf(state);
  const items = (await brainstorm.logs.specification.state()).filter((item) => item.plan_name === record.plan_name);
  const specifications = await Promise.all(items.map((item) => planSpecificationOf(brainstorm, item)));
  return specifications.filter((specification) => specification.repo === state.repo);
}

/** One store of a plan and the ids of the plan's specifications in its repository. */
export type PlanStoreShare = { store: string; specifications: string[] };

/**
 * Every store of the plan `state` belongs to, in landing order: by each store's first specification in a topological
 * order of all the plan's specifications (built-on first, ties in brainstorm order), which also orders repositories
 * that build on each other in both directions. A store is named from its repository even before the approval made it;
 * the store `state` is one of them, last when it has no specification.
 */
export async function planStoresInLandingOrder(state: PlanState): Promise<PlanStoreShare[]> {
  const planName = planNameOf(state.plan);
  const { brainstorm, record } = await planRecordOf(state);
  const shares = new Map<string, string[]>();
  for (const item of linkedOrder(String(record.plan_name), await brainstorm.logs.specification.state())) {
    const store = `${basename(await specificationRepo(brainstorm, item))}/${planName}`;
    shares.set(store, [...(shares.get(store) ?? []), item.id]);
  }
  if (!shares.has(state.plan)) shares.set(state.plan, []);
  return [...shares].map(([store, specifications]) => ({ store, specifications }));
}

/**
 * What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
 * Requirements and Constraints as bullets, each only with entries.
 * - The approval compares an open wave's goal with this render: any change of it changes every open wave's goal
 */
export function specificationMarkdown(specification: PlanSpecification): string {
  const section = (heading: string, entries: string[]) => (entries.length === 0 ? [] : [`### ${heading}`, ...entries.map((entry) => `- ${entry}`), ""]);
  const { id, title, today, requirements, constraints } = specification;
  return [`## ${id}: ${title}`, "", `From: ${id}`, "", ...section("Today", today), ...section("Requirements", requirements), ...section("Constraints", constraints)].join("\n");
}

/** Throws `invalid` unless every id of `ids` is a specification of `plan`; `action` starts the error's text. */
export async function requireSpecifications(action: string, plan: string, ids: readonly string[]): Promise<void> {
  const known = (await planSpecifications(plan)).map((specification) => specification.id);
  const unknown = ids.filter((id) => !known.includes(id));
  if (unknown.length > 0) throw new FactoryError("invalid", `${action}: no specification ${unknown.join(", ")} in the plan ${plan} (its specifications: ${known.join(", ") || "none"})`);
}

/**
 * The plan store `<basename(repo)>/<planName>` with its central branch `planName` off `target`, by default the
 * branch checked out in `repo`, its worktree and plan log. Replaces what a creation that was cut off left, `refused` when work
 * lies in it; the caller holds the claim on the store.
 */
export async function createPlanStore(repo: string, planName: string, brainstormRepo: string, origin: string | undefined, givenTarget?: string): Promise<PlanState> {
  const plan = `${basename(repo)}/${planName}`;
  const branch = planName;
  if ((await readPlanState(plan)) !== null) throw new FactoryError("refused", `the store ${plan} exists already; choose another name`);
  const target = givenTarget ?? (await checkedOutBranch(runCommand, repo));
  await requireTarget(repo, target);
  const central = { kind: "plan", id: plan, repo, branch, target, rules: RULES.plan } as const;
  await removeLeftover({ ...central, worktree: null });
  return forkCentral({ ...central, base: target }, async ({ worktree }) => {
    await create(plan, ["run"]);
    // A plan's fork always has a worktree, a declared event always folds to a state.
    const declared = { kind: "declared", repo, planName, branch, worktree: worktree!, target, brainstormRepo, origin: origin ?? null } as const;
    return (await appendPlanEvent(plan, declared))!;
  });
}

/** The plan's central branch as the shared code of `central-worktree/` takes it. */
export const planCentral = ({ plan, repo, branch, target, worktree }: PlanState): CentralBranch => ({ kind: "plan", id: plan, repo, branch, target, worktree, rules: RULES.plan, sources: [] });

/**
 * Brings `plan.target`'s tip into the central branch (`syncCentral`), proven or not: what works on that tip proves it.
 * The central worktree's uncommitted changes that do not apply on the synced tip fail it; the worktree was reset.
 */
export async function syncPlanCentral(plan: PlanState): Promise<{ tip: string; conflicts: string[] }> {
  const central = planCentral(plan);
  const { tip, conflicts, refusedMove } = await syncCentral(central);
  if (refusedMove !== undefined) throw syncMoveError(central, refusedMove.output);
  return { tip, conflicts: conflicts.flatMap(({ files }) => files) };
}

/** Why a sync's conflict stops its caller, and the merge that resolves it. */
export function syncConflictText(plan: PlanState, conflicts: readonly string[]): string {
  return `merging ${plan.target} into the central branch ${plan.branch} conflicts on ${conflicts.join(", ")}; ${manualTargetMergeText(plan)}`;
}

/**
 * How an agent merges the plan's target into its central branch itself: in a temporary worktree, since a landing or
 * sync that runs meanwhile resets the plan's central worktree and loses edits made there. Its merges know the landed
 * branches as the factory's do, else they would conflict on landed goals.
 */
export function manualTargetMergeText({ repo, branch, target, worktree }: PlanState): string {
  return [
    `merge ${target} into ${branch} in a temporary worktree, never by editing in the plan's central worktree ${worktree}:`,
    `\`git -C ${repo} worktree add --detach <temporary folder> ${branch}\`,`,
    `there \`${LANDED_HISTORY_MERGE} ${target}\`, resolve the conflicts and commit,`,
    `then \`git -C ${worktree} merge --ff-only <the merge commit>\``,
    `(refused when ${branch} moved meanwhile: \`${LANDED_HISTORY_MERGE} ${branch}\` in the temporary worktree and try again),`,
    `then \`git -C ${repo} worktree remove <temporary folder>\``,
  ].join(" ");
}

/** The plan stores `waves` name. */
export function planStoresOf(waves: readonly { plan: string | null }[]): Set<string> {
  return new Set(waves.flatMap(({ plan }) => (plan === null ? [] : [plan])));
}

/**
 * Whether the last landing of a plan of `repo`, found through its waves however old, brought `commit` to the target; one
 * it only found there does not count. The plans are read each time: one can land after its last wave ended.
 */
export async function isPlanLanding(repo: string, commit: string): Promise<boolean> {
  for (const store of planStoresOf(await waveMerges(repo))) {
    const plan = await readPlanState(store);
    if (plan?.repo !== repo || plan.landed === null) continue;
    if (plan.landed.commit === commit && !plan.landed.foundOnTarget) return true;
  }
  return false;
}

/** The plan steps of declaring and updating a wave, handed to `declareWave` and `updateWave`; `requireSpecifications` is their look at its goals. */
export const wavePlanSteps = (requireSpecifications: WavePlanSteps["requireSpecifications"]): WavePlanSteps => ({
  requireSpecifications,
  withGoalsKept: async (action, plan, ids, write) => {
    const { brainstormRepo } = await requirePlanState(plan);
    return withPlanRecordsLock(brainstormRepo, async () => {
      await requireSpecifications(action, plan, ids);
      return write();
    });
  },
  readPlan: readPlanState,
  // The tip a wave's proof runs on holds what landed on the plan's target meanwhile.
  syncCentralBranch: async (plan) => {
    const { conflicts } = await syncPlanCentral(plan);
    const stop = await conflictStop(plan, conflicts);
    if (stop !== null) throw new FactoryError("refused", `waves.start: ${stop}, then start the wave again`);
  },
  isPlanLanding,
});

/** `wavePlanSteps` for a caller that only needs the goals to belong to the plan. */
export const WAVE_PLAN_STEPS = wavePlanSteps(requireSpecifications);

/** The tip of a wave's target a `waves.retry` works from: a plan's central branch synced first, `conflict` when that sync conflicts. */
async function waveRetryBase(declaration: WaveDeclaration): Promise<{ commit: string; conflict: string | null }> {
  const plan = declaration.plan === null ? null : await readPlanState(declaration.plan);
  if (plan === null) return { commit: await tipOf(declaration.repo, declaration.target), conflict: null };
  const { tip, conflicts } = await syncPlanCentral(plan);
  return { commit: tip, conflict: await conflictStop(plan, conflicts) };
}

/** Why a sync's conflicts keep a wave from working on the plan's tip; null without one, or while a fix wave resolves one. */
async function conflictStop(plan: PlanState, conflicts: readonly string[]): Promise<string | null> {
  if (conflicts.length === 0 || (await wavesOfPlan(plan)).some(isConflictWaveOpen)) return null;
  return syncConflictText(plan, conflicts);
}

/**
 * The conflict of the plan's central branch with its target that the wave was declared to resolve; null for any other wave.
 * One a wave met itself is of a later task, or of a wave with a goal, whose tasks come after its declaration.
 */
export function planConflictOf(fold: OpenOrEndedWave["fold"]): Pick<WaveConflict, "key" | "onto" | "from"> | null {
  const { tasks, conflicts } = fold;
  const hasGoal = "hasGoal" in fold ? fold.hasGoal : fold.goal !== undefined;
  if (hasGoal) return null;
  return conflicts.find(({ key, from }) => key === tasks[0]?.key && from?.kind === "target") ?? null;
}

export function isConflictWaveOpen(wave: OpenOrEndedWave): boolean {
  return planConflictOf(wave.fold) !== null && isOpenWave(wave);
}

/** Whether every wave of the plan's own work among `waves` was cancelled; a fix wave for a conflict with the target is none of it. */
export function isPlanWorkCancelled(waves: readonly OpenOrEndedWave[]): boolean {
  return waves.every(({ fold }) => fold.stage === "cancelled" || planConflictOf(fold) !== null);
}

/** The plan steps of retrying a wave, handed to `retryWave` and `retryOnGreenTarget`. */
export const WAVE_RETRY_STEPS: RetryPlanSteps = { retryBase: waveRetryBase, isPlanLanding };

/** The waves of the plan, oldest first. */
export async function wavesOfPlan(plan: PlanState): Promise<WaveFile[]> {
  return listWaves({ plan: plan.plan });
}

/** The ids of the specifications merged waves among `waves` serve. */
export function mergedGoals(waves: readonly Pick<WaveFold, "stage" | "specifications">[]): Set<string> {
  const mergedWaves = waves.filter((wave) => wave.stage === "merged");
  return new Set(mergedWaves.flatMap((wave) => wave.specifications ?? []));
}

/** Whether the plan with `waves` in all its stores is built: every wave final, one merged, and a merged one for each of `specificationIds`. */
export function isPlanBuilt(waves: readonly OpenOrEndedWave[], specificationIds: readonly string[]): boolean {
  const folds = waves.map((wave) => wave.fold);
  const mergedIds = mergedGoals(folds);
  const isEveryWaveFinal = folds.every((fold) => waveFinal(fold.stage));
  return isEveryWaveFinal && folds.some((fold) => fold.stage === "merged") && specificationIds.every((id) => mergedIds.has(id));
}

/** The wave whose final stage came last; undefined for no wave. */
export function lastEndedWave<Wave extends OpenOrEndedWave>(waves: Wave[]): Wave | undefined {
  // A final wave's open span began at its final stage.
  const endedAt = ({ fold }: OpenOrEndedWave) => (waveFinal(fold.stage) ? fold.spent.since : "");
  return waves.toSorted((first, second) => endedAt(first).localeCompare(endedAt(second))).at(-1);
}

/** The `waves` of `plan` its last landing does not cover (`lastLandingCovers`). */
export function newlyCoveredWaves<Wave extends OpenOrEndedWave>(plan: PlanState, waves: readonly Wave[]): Wave[] {
  return waves.filter((wave) => !lastLandingCovers(plan, wave.declaration.createdAt));
}

/** Whether `plan` landed and its landing covers all of `waves`, all of its store (a later one reopens it); false for a store without a plan. */
export function isLandedWith(plan: PlanState | null, waves: readonly OpenOrEndedWave[]): boolean {
  return plan !== null && plan.landed !== null && newlyCoveredWaves(plan, waves).length === 0;
}

/** The lock a landing of the plan store holds: one at a time, across processes. */
export const landingLockPath = (store: string) => join(factoryHome(), "locks", `plan-${store.replaceAll("/", "-")}`);

/** The landing of `plan` that moved the target but did not end: it runs (`landingLockPath` is held) or was interrupted. */
export async function unfinishedLanding({ plan, repo, target }: PlanState): Promise<LandingIntent | null> {
  const intent = await readLandingIntent(plan);
  if (intent === null) return null;
  const hasTargetMoved = await isAncestor(runCommand, repo, intent.commit, `refs/heads/${target}`);
  return hasTargetMoved ? intent : null;
}

/** `isLandedWith` for a caller that has not read the store's waves: it reads every wave record. */
export async function isPlanLanded(store: string): Promise<boolean> {
  const plan = await readPlanState(store);
  if (plan?.landed == null) return false;
  return isLandedWith(plan, await wavesOfPlan(plan));
}
