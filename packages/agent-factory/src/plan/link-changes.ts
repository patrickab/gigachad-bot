/**
 * What follows a change of links between goals, or of the plan a goal belongs to (contract wave-links): the factory acts
 * on it at once instead of at the next sweep of due plans.
 * - `linksChanged` only wakes what decides for itself: the runners of the goals' open waves and the due plans
 *   (`plan-due.ts`), which declare missing waves, wake freed ones and land finished plans. So it is safe to repeat, and
 *   a lost call is made up for by the sweep
 * - `withLinksChanged` wraps a write of the brainstorm (`brainstorm.call`, the supervisor's `brainstorm` tool). What
 *   changed is read from the goals before and after it, so it also covers the goals a plan's new name moved, the goals that
 *   linked to a deleted one and a write whose plan then failed to start
 * - A write that gives a plan its commit message wakes the due plans too: the plan's landing may have waited for it
 * - Nothing here undoes or fails the write: every failure is recorded as a tool failure of the factory
 * - A link removed from a wave that merged into its plan takes no code back out: the branch is never rewritten. The
 *   writer and the wave's supervisor are told which code still lands with the plan
 * - A deleted goal another one links to holds that one's plan back. Once its wave merged no runner tells of it, so the
 *   writer and that wave's supervisor are told here
 */
import type { Item } from "memory-store";
import { card } from "../base/card.ts";
import { isAncestor, isCommitPresent } from "../base/git.ts";
import { isSandboxCall, runCommand } from "../base/run.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { goalLinksOf, goalsLosingUpstream, hasOtherLinksOrPlan } from "../wave-graph/goal-links.ts";
import { waveFinal, type WaveFold } from "../wave/wave-record.ts";
import { listWaves, noteToSupervisor, pokeWave } from "../wave/wave-store.ts";
import { landingCommitOf, requireBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { pokeDuePlans, recordFailure } from "./plan-due.ts";
import { storeOf } from "./plan-startable.ts";
import { lastLandingCovers, readPlanState } from "./plan-state.ts";
import { specificationRepo } from "./plan-store.ts";

type LinkContext = { env?: RunnerEnv; origin?: string };

/** Lets the factory act on changed links or plan names of these goals. Called after the write; safe to repeat. */
export async function linksChanged(brainstormRepo: string, goalIds: readonly string[], { env }: LinkContext): Promise<void> {
  if (goalIds.length === 0) return;
  if (!isSandboxCall()) {
    await wakeOpenWaves(brainstormRepo, goalIds, env).catch((error: unknown) => recordFailure("wake the waves of changed links", error));
  }
  await pokeDuePlans(brainstormRepo, { env });
}

/**
 * Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, and wakes
 * a landing it gave a commit message, both also when it throws after writing. `notes`: what the writer has to know of the links it removed.
 */
export async function withLinksChanged<Answer>(brainstorm: Brainstorm, context: LinkContext, write: () => Promise<Answer>): Promise<{ answer: Answer; notes: string[] }> {
  const goalsBefore = await brainstorm.logs.specification.state();
  const plansBefore = await brainstorm.logs.plan.state();
  let notes: string[] = [];
  let answer: Answer;
  try {
    answer = await write();
  } finally {
    notes = await actOnChanges(brainstorm, goalsBefore, context).catch(async (error: unknown) => {
      await recordFailure("act on changed links", error);
      return [];
    });
    await wakeLandingWithMessage(brainstorm, plansBefore, context).catch((error: unknown) => recordFailure("wake a landing with its commit message", error));
  }
  return { answer, notes };
}

/** Runs the due plans when a plan that had no commit message in `plansBefore` has one now. */
async function wakeLandingWithMessage(brainstorm: Brainstorm, plansBefore: readonly Item[], { env }: LinkContext): Promise<void> {
  const idsWithoutMessage = new Set(plansBefore.filter((plan) => landingCommitOf(plan) === null).map((plan) => plan.id));
  const plans = await brainstorm.logs.plan.state();
  const hasNewMessage = plans.some((plan) => idsWithoutMessage.has(plan.id) && landingCommitOf(plan) !== null);
  if (hasNewMessage) await pokeDuePlans(brainstorm.repo, { env });
}

async function actOnChanges(brainstorm: Brainstorm, goalsBefore: readonly Item[], context: LinkContext): Promise<string[]> {
  const goals = await brainstorm.logs.specification.state();
  const beforeById = new Map(goalsBefore.map((goal) => [goal.id, goal]));
  const changedGoals = goals.filter((goal) => hasOtherLinksOrPlan(beforeById.get(goal.id), goal));
  const notes: string[] = [];
  try {
    for (const goal of changedGoals) {
      const remainingIds = new Set(goalLinksOf(goal, goals).map((link) => link.id));
      const goalBefore = beforeById.get(goal.id);
      const linksBefore = goalBefore === undefined ? [] : goalLinksOf(goalBefore, goalsBefore);
      const unlinkedIds = new Set(linksBefore.map((link) => link.id).filter((id) => !remainingIds.has(id)));
      const unlinkedGoals = goals.filter(({ id }) => unlinkedIds.has(id));
      notes.push(...(await tellKeptCode(brainstorm, goal, unlinkedGoals)));
    }
    notes.push(...(await tellHeldLandings(brainstorm, goalsBefore, goals)));
  } finally {
    const affectedGoals = [...changedGoals, ...goalsLosingUpstream(goalsBefore, goals)];
    await linksChanged(brainstorm.repo, [...new Set(affectedGoals.map((goal) => goal.id))], context);
  }
  return notes;
}

/** The waves of any stage that serve `goal`, oldest first; none while its repository does not resolve. */
async function wavesServing(brainstorm: Brainstorm, goal: Item): Promise<WaveFold[]> {
  const repo = await specificationRepo(brainstorm, goal).catch(() => null);
  if (repo === null) return [];
  const waves = await listWaves({ repo, plan: storeOf(repo, String(goal.plan_name)) });
  return waves.map((wave) => wave.fold).filter((fold) => fold.specifications?.includes(goal.id));
}

/** A look of the runner of each open wave of the goals: it may merge now, takes in a new upstream or tells of a lost one. */
async function wakeOpenWaves(brainstormRepo: string, goalIds: readonly string[], env: RunnerEnv | undefined): Promise<void> {
  const brainstorm = requireBrainstorm(brainstormRepo);
  const goals = await brainstorm.logs.specification.query((goal) => goalIds.includes(goal.id));
  const waves = (await Promise.all(goals.map((goal) => wavesServing(brainstorm, goal)))).flat();
  const openIds = new Set(waves.filter((wave) => !waveFinal(wave.stage)).map((wave) => wave.id));
  for (const id of openIds) await pokeWave(id, env);
}

/** Tells the supervisor of the goal's merged wave, and answers, which code of `unlinkedGoals` still lands with its plan. */
async function tellKeptCode(brainstorm: Brainstorm, goal: Item, unlinkedGoals: readonly Item[]): Promise<string[]> {
  if (unlinkedGoals.length === 0) return [];
  const wave = (await wavesServing(brainstorm, goal)).findLast(({ stage }) => stage === "merged");
  if (wave === undefined) return [];
  const notes: string[] = [];
  for (const unlinkedGoal of unlinkedGoals) {
    // Inside one plan both land together, linked or not.
    if (unlinkedGoal.plan_name === goal.plan_name) continue;
    const upstream = (await wavesServing(brainstorm, unlinkedGoal)).findLast(({ stage }) => stage === "merged");
    if (upstream === undefined || !(await landsWith(upstream, wave))) continue;
    const headline = `the code of wave ${upstream.tag} lands with plan ${goal.plan_name}`;
    const detail = `${goal.id} no longer links to ${unlinkedGoal.id}, but its wave ${wave.tag} had merged with that code, and the plan's branch is not rewritten.`;
    const text = `${headline}: ${detail}`;
    await noteToSupervisor(wave.id, text, null, "plan", card("plan", "quiet", headline, { text: detail }));
    notes.push(text);
  }
  return notes;
}

/** Tells the supervisor of each merged wave, and answers, which plan a goal deleted by the write now holds back. */
async function tellHeldLandings(brainstorm: Brainstorm, goalsBefore: readonly Item[], goals: readonly Item[]): Promise<string[]> {
  const remainingIds = new Set(goals.map((goal) => goal.id));
  const deletedIds = new Set(goalsBefore.map((goal) => goal.id).filter((id) => !remainingIds.has(id)));
  if (deletedIds.size === 0) return [];
  const notes: string[] = [];
  for (const goal of goals) {
    const lostIds = goalLinksOf(goal, goals).map((link) => link.id).filter((id) => deletedIds.has(id));
    if (lostIds.length === 0) continue;
    const wave = (await wavesServing(brainstorm, goal)).findLast(({ stage }) => stage === "merged");
    if (wave === undefined || wave.plan === null) continue;
    const plan = await readPlanState(wave.plan);
    if (plan === null || lastLandingCovers(plan, wave.createdAt)) continue;
    const headline = `plan ${goal.plan_name} cannot land`;
    const detail = `${goal.id}, whose wave ${wave.tag} merged, links to the deleted ${lostIds.join(", ")}: remove that link with graph.apply.`;
    const text = `${headline}: ${detail}`;
    await noteToSupervisor(wave.id, text, null, "plan", card("plan", "attention", headline, { text: detail }));
    notes.push(text);
  }
  return notes;
}

/** Whether the merged `wave` brought the commits of the merged wave `upstream` into its plan, whose target lacks them. */
async function landsWith(upstream: WaveFold, wave: WaveFold): Promise<boolean> {
  const upstreamTip = upstream.merge?.ref;
  const mergedAt = wave.merge?.to;
  if (upstream.repo !== wave.repo || upstreamTip === undefined || mergedAt === undefined || wave.plan === null) return false;
  if (!(await isCommitPresent(runCommand, wave.repo, upstreamTip))) return false;
  if (!(await isAncestor(runCommand, wave.repo, upstreamTip, mergedAt))) return false;
  const plan = await readPlanState(wave.plan);
  return plan !== null && !(await isAncestor(runCommand, wave.repo, upstreamTip, `refs/heads/${plan.target}`));
}
