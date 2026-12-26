/**
 * Which waves a wave or a plan has as upstreams, of any plan and repository, and how far each is (contracts wave-links
 * and wave-upstreams): the one place that joins the stored links with waves. Nobody else reads `fold.after` to learn
 * what a wave waits for.
 * - A wave that serves goals (`specifications`) has the links of its goals' records; the `after` an earlier release
 *   stored for it is not read. Any other wave has the waves of its `after`
 * - Links name goals: a goal's upstream wave is the newest one that serves it and is not cancelled, else the newest
 *   cancelled one, in the store of the plan the goal belongs to now. So a replacement is the upstream at once
 * - With `waves` handed in the caller shows a view: an upstream that cannot be read is `open`, its `wave` null, and a wave
 *   whose plan or brainstorm is gone has none. Without them the caller acts on the answer: both throw
 * - The calls of a view that hand in the same array share what they read: the array is one look, a later look has its own
 * - Only states of the dependent's own repository are read from git: `held` looks at the branch the dependent's plan
 *   lands on, and a wave of another plan that landed there squashed is `open` until then, since its commits cannot
 *   reach the dependent
 * - Consumes the pure rules of `wave-graph/goal-links.ts`, the records of `plan/brainstorm.ts` and `plan/plan-state.ts`,
 *   and the waves of `wave-store.ts`. Reads only: it writes nothing and wakes nobody
 */
import { basename } from "node:path";
import type { Item } from "memory-store";
import type { PlanState, WaveMerge } from "../answers.ts";
import { isAncestor, isCommitPresent, primaryCheckout } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { FactoryError, short } from "../base/util.ts";
import { findBrainstorm, requireBrainstorm } from "../plan/brainstorm.ts";
import { lastLandingCovers, readPlanState } from "../plan/plan-state.ts";
import { goalLinksOf, linksHolding, type GoalLink, type LinkStep, type UpstreamState } from "../wave-graph/goal-links.ts";
import { waveFinal, type WaveFile, type WaveFold } from "./wave-record.ts";
import { isWaveId, listReadableWaves, listWaves, planNameOf, readWave, UnreadableWave } from "./wave-store.ts";

export type WaveUpstream = {
  /** A wave without goals: the upstream wave's id, reason null. */
  link: GoalLink;
  /** The upstream's current wave; null when it has none, was deleted or removed, or cannot be read (`open`). */
  wave: WaveFold | null;
  /** The plan name of the upstream; null: a wave of no plan, or a deleted goal. */
  planName: string | null;
  state: UpstreamState;
  isSameRepository: boolean;
  isSamePlan: boolean;
};

/** An upstream before git is asked: `stateWithoutWave` when there is no wave to judge. */
type FoundUpstream = Omit<WaveUpstream, "state" | "wave"> & ({ wave: WaveFold } | { wave: null; stateWithoutWave: UpstreamState });

/** Who waits: its repository, its plan's name, and the branch that has to hold what it builds on when its plan lands. */
type Dependent = { repo: string; planName: string | null; target: string };

/** The records and waves of one lookup, each read once. */
type Reads = {
  /** Whether the caller shows a view instead of acting on the answer. */
  isView: boolean;
  plan(store: string): Promise<PlanState | null>;
  /** The live specification records of the brainstorm of `brainstormRepo`. */
  specifications(brainstormRepo: string): Promise<Item[]>;
  /** The primary checkout of the repository a specification names; a path that is no repository stays as it is, no wave is built there. */
  repository(path: string): Promise<string>;
  /** The waves of a plan store, oldest first; `hasUnreadable`: one is missing among them. */
  storeWaves(store: string): Promise<{ folds: WaveFold[]; hasUnreadable: boolean }>;
  /** One wave; null: it was removed, "unreadable": a view goes on without it. */
  wave(id: string): Promise<WaveFold | null | "unreadable">;
};

function readOnce<T>(read: (key: string) => Promise<T>): (key: string) => Promise<T> {
  const answers = new Map<string, Promise<T>>();
  return (key) => {
    const answer = answers.get(key) ?? read(key);
    answers.set(key, answer);
    return answer;
  };
}

/** `known`: the folds read already, null when the caller acts on the answer and an unreadable wave must throw. */
function readsOver(known: readonly WaveFold[] | null): Reads {
  const knownFolds = known ?? [];
  const isView = known !== null;
  return {
    isView,
    plan: readOnce(readPlanState),
    specifications: readOnce(async (brainstormRepo) => (isView && findBrainstorm(brainstormRepo) === null ? [] : requireBrainstorm(brainstormRepo).logs.specification.state())),
    repository: readOnce((path) => primaryCheckout(runCommand, path).then(({ primary }) => primary, () => path)),
    storeWaves: readOnce(async (store) => {
      const filter = { plan: store, skipIds: new Set(knownFolds.map((fold) => fold.id)) };
      const { waves, unreadable } = isView ? await listReadableWaves(filter) : { waves: await listWaves(filter), unreadable: [] };
      const folds = [...knownFolds.filter((fold) => fold.plan === store), ...waves.map((file) => file.fold)];
      const oldestFirst = folds.sort((first, second) => first.createdAt.localeCompare(second.createdAt) || first.id.localeCompare(second.id));
      return { folds: oldestFirst, hasUnreadable: unreadable.length > 0 };
    }),
    wave: readOnce(async (id) => {
      const knownFold = knownFolds.find((fold) => fold.id === id);
      if (knownFold !== undefined) return knownFold;
      try {
        return (await readWave(id)).fold;
      } catch (error) {
        if (isView && error instanceof UnreadableWave) return "unreadable";
        if (error instanceof FactoryError && error.code === "not_found") return null;
        throw error;
      }
    }),
  };
}

const viewReads = new WeakMap<readonly WaveFile[], Reads>();

/** The reads of the look `waves` was listed for. */
function readsOfView(waves: readonly WaveFile[]): Reads {
  const reads = viewReads.get(waves) ?? readsOver(waves.map((file) => file.fold));
  viewReads.set(waves, reads);
  return reads;
}

/** Whether the wave's upstreams follow from its goals' links; any other wave names them in `after`. */
export const servesGoals = (fold: Pick<WaveFold, "specifications">): boolean => (fold.specifications ?? []).length > 0;

/** The links of the goals `goalIds`, in stored order, one per upstream. */
function linksOfGoals(goalIds: ReadonlySet<string>, specifications: readonly Item[]): GoalLink[] {
  const links = specifications.filter((specification) => goalIds.has(specification.id)).flatMap((goal) => goalLinksOf(goal, specifications));
  const firstLinks = new Map<string, GoalLink>();
  for (const link of links) if (!firstLinks.has(link.id)) firstLinks.set(link.id, link);
  return [...firstLinks.values()];
}

/** The links of the goals a wave serves to goals beside them: a link among them holds nothing back. */
function linksBeyondGoals(goalIds: readonly string[], specifications: readonly Item[]): GoalLink[] {
  const servedIds = new Set(goalIds);
  return linksOfGoals(servedIds, specifications).filter((link) => !servedIds.has(link.id));
}

/** Whether a wave serving `goalIds` has upstreams, so is declared queued. */
export async function hasGoalUpstreams(brainstormRepo: string, goalIds: readonly string[]): Promise<boolean> {
  const specifications = await requireBrainstorm(brainstormRepo).logs.specification.state();
  return linksBeyondGoals(goalIds, specifications).length > 0;
}

async function goalUpstream(link: GoalLink, brainstormRepo: string, dependent: Omit<Dependent, "target">, reads: Reads): Promise<FoundUpstream> {
  const goal = (await reads.specifications(brainstormRepo)).find((specification) => specification.id === link.id);
  // Where a deleted goal was to be built is not known; it counts as the dependent's own repository, whose upstreams need not merge before a wave is declared.
  if (goal === undefined) return { link, wave: null, stateWithoutWave: "deleted", planName: null, isSameRepository: true, isSamePlan: false };
  const planName = String(goal.plan_name);
  const repo = await reads.repository((goal.repo as string) || brainstormRepo);
  const { folds, hasUnreadable } = await reads.storeWaves(`${basename(repo)}/${planName}`);
  const serving = folds.filter((fold) => fold.repo === repo && fold.specifications?.includes(link.id));
  const wave = serving.findLast((fold) => fold.stage !== "cancelled") ?? serving.at(-1);
  const place = { link, planName, isSameRepository: repo === dependent.repo, isSamePlan: planName === dependent.planName };
  // The wave that cannot be read may be the goal's, or replace its cancelled one.
  const isWaveUnknown = hasUnreadable && (wave === undefined || wave.stage === "cancelled");
  if (isWaveUnknown) return { ...place, wave: null, stateWithoutWave: "open" };
  return wave === undefined ? { ...place, wave: null, stateWithoutWave: "no_wave" } : { ...place, wave };
}

/** The wave `id` a wave without goals names. */
async function namedUpstream(id: string, dependent: WaveFold, reads: Reads): Promise<FoundUpstream> {
  const link = { id, reason: null };
  const ownPlanName = dependent.plan === null ? null : planNameOf(dependent.plan);
  const wave = await reads.wave(id);
  if (wave === null || wave === "unreadable") {
    // `removalBlockers` lets a wave go under a started one only once it merged.
    const stateOfRemoved = dependent.started ? "merged" : "deleted";
    return { link, wave: null, stateWithoutWave: wave === null ? stateOfRemoved : "open", planName: ownPlanName, isSameRepository: true, isSamePlan: true };
  }
  const planName = wave.plan === null ? null : planNameOf(wave.plan);
  return { link, wave, planName, isSameRepository: wave.repo === dependent.repo, isSamePlan: planName === ownPlanName };
}

async function findUpstreams(fold: WaveFold, reads: Reads): Promise<FoundUpstream[]> {
  if (!servesGoals(fold)) return Promise.all(fold.after.map((id) => namedUpstream(id, fold, reads)));
  const plan = fold.plan === null ? null : await reads.plan(fold.plan);
  if (plan === null && reads.isView) return [];
  if (plan === null) throw new FactoryError("not_found", `wave ${short(fold.id)} serves goals of ${fold.plan ?? "no plan"}, which is no plan store: its links are unknown`);
  const links = linksBeyondGoals(fold.specifications!, await reads.specifications(plan.brainstormRepo));
  return Promise.all(links.map((link) => goalUpstream(link, plan.brainstormRepo, { repo: fold.repo, planName: plan.planName }, reads)));
}

/** Whether the wave's merge brought its own commits; not known without its ref, so no. */
async function isMergedWithHistory(repo: string, merge: WaveMerge | null): Promise<boolean> {
  if (merge?.ref === undefined || !(await isCommitPresent(runCommand, repo, merge.ref))) return false;
  return isAncestor(runCommand, repo, merge.ref, merge.to);
}

/** Whether `target` holds the wave's merge, or a landing of its plan that covers it; a branch that is gone holds nothing. */
async function isHeldBy(target: string, wave: WaveFold, reads: Reads): Promise<boolean> {
  if (!(await isCommitPresent(runCommand, wave.repo, `refs/heads/${target}`))) return false;
  const plan = wave.plan === null ? null : await reads.plan(wave.plan);
  const landedCommit = plan !== null && lastLandingCovers(plan, wave.createdAt) ? plan.landed?.commit : undefined;
  for (const commit of [wave.merge?.to, landedCommit]) {
    if (commit === undefined || !(await isCommitPresent(runCommand, wave.repo, commit))) continue;
    if (await isAncestor(runCommand, wave.repo, commit, `refs/heads/${target}`)) return true;
  }
  return false;
}

async function stateOf(upstream: FoundUpstream, dependent: Dependent, reads: Reads): Promise<UpstreamState> {
  if (upstream.wave === null) return upstream.stateWithoutWave;
  const { wave, isSameRepository, isSamePlan } = upstream;
  if (wave.stage === "cancelled") return "cancelled";
  if (wave.stage !== "merged") return wave.isBuilt ? "built" : "open";
  if (!isSameRepository) return "merged";
  if (await isHeldBy(dependent.target, wave, reads)) return "held";
  const canReachDependent = isSamePlan || (await isMergedWithHistory(wave.repo, wave.merge));
  return canReachDependent ? "merged" : "open";
}

function withStates(found: readonly FoundUpstream[], dependent: Dependent, reads: Reads): Promise<WaveUpstream[]> {
  const withState = async (upstream: FoundUpstream): Promise<WaveUpstream> => {
    const { link, wave, planName, isSameRepository, isSamePlan } = upstream;
    return { link, wave, planName, state: await stateOf(upstream, dependent, reads), isSameRepository, isSamePlan };
  };
  return Promise.all(found.map(withState));
}

/** The upstreams of the wave, in stored order. `waves`: the waves a view read already; a missing one is read. */
export async function waveUpstreams(fold: WaveFold, waves?: readonly WaveFile[]): Promise<WaveUpstream[]> {
  const reads = waves === undefined ? readsOver(null) : readsOfView(waves);
  const found = await findUpstreams(fold, reads);
  if (found.length === 0) return [];
  const plan = fold.plan === null ? null : await reads.plan(fold.plan);
  const dependent = { repo: fold.repo, planName: plan?.planName ?? null, target: plan?.target ?? fold.target };
  return withStates(found, dependent, reads);
}

/** `waveUpstreams` without their states, which run git to judge. */
export async function namedUpstreams(fold: WaveFold, waves?: readonly WaveFile[]): Promise<Pick<WaveUpstream, "link" | "wave">[]> {
  return findUpstreams(fold, waves === undefined ? readsOver(null) : readsOfView(waves));
}

/** The upstreams of every goal the plan has in the repository of its store, each goal's own and one entry per upstream. */
export async function planUpstreams(plan: PlanState): Promise<WaveUpstream[]> {
  const reads = readsOver(null);
  const { brainstormRepo } = plan;
  const specifications = await reads.specifications(brainstormRepo);
  const goalIds = new Set<string>();
  for (const specification of specifications.filter((candidate) => candidate.plan_name === plan.planName)) {
    if ((await reads.repository((specification.repo as string) || brainstormRepo)) === plan.repo) goalIds.add(specification.id);
  }
  const found = await Promise.all(linksOfGoals(goalIds, specifications).map((link) => goalUpstream(link, brainstormRepo, plan, reads)));
  return withStates(found, plan, reads);
}

/** The upstreams that still hold back `step`; empty: it may go on. */
export function upstreamsHolding(step: LinkStep, upstreams: readonly WaveUpstream[]): WaveUpstream[] {
  const holding = new Set(linksHolding(step, upstreams));
  return upstreams.filter((upstream) => holding.has(upstream.link));
}

/** Why an upstream does not go on by itself, or is not known to; null for one that does. */
const STANDSTILL: Partial<Record<UpstreamState, string>> = { no_wave: "has no wave yet", cancelled: "was cancelled", deleted: "was deleted" };

/** How a person reads the upstream: its wave's tag, or the goal without one, its plan, and why it cannot go on by itself. */
export function upstreamText({ link, wave, planName, state }: WaveUpstream): string {
  const isWaveNamed = isWaveId(link.id);
  const nameWithoutWave = isWaveNamed ? `wave ${short(link.id)}` : `goal ${link.id}`;
  const name = wave === null ? nameWithoutWave : `wave ${wave.tag}`;
  const place = planName === null ? "" : ` of plan ${planName}`;
  const isUnreadable = wave === null && state === "open";
  const unreadableText = isWaveNamed ? "cannot be read" : "has a wave that cannot be read";
  const standstill = isUnreadable ? unreadableText : STANDSTILL[state];
  return `${name}${place}${standstill === undefined ? "" : `, which ${standstill}`}`;
}

/** The waves not final that have `fold` as an upstream, also of other plans. `waves`: every open wave the caller read. */
export async function wavesLinkedTo(fold: WaveFold, waves: readonly WaveFile[]): Promise<WaveFold[]> {
  const reads = readsOfView(waves);
  const candidates = waves.map((file) => file.fold).filter((other) => other.id !== fold.id && !waveFinal(other.stage));
  const linked: WaveFold[] = [];
  for (const candidate of candidates) {
    const upstreams = await findUpstreams(candidate, reads);
    if (upstreams.some(({ wave }) => wave?.id === fold.id)) linked.push(candidate);
  }
  return linked;
}

/** The goals beside the wave's own that link to one it serves and whose plan has not landed: they still need its record. */
async function goalsAwaiting(fold: WaveFold, waves: readonly WaveFile[]): Promise<Item[]> {
  const reads = readsOfView(waves);
  const plan = fold.plan === null || !servesGoals(fold) ? null : await reads.plan(fold.plan);
  if (plan === null) return [];
  const servedIds = new Set(fold.specifications);
  const specifications = await reads.specifications(plan.brainstormRepo);
  const linking = specifications.filter((goal) => !servedIds.has(goal.id) && goalLinksOf(goal, specifications).some((link) => servedIds.has(link.id)));
  const awaiting: Item[] = [];
  for (const goal of linking) {
    const repo = await reads.repository((goal.repo as string) || plan.brainstormRepo);
    const goalPlan = await reads.plan(`${basename(repo)}/${String(goal.plan_name)}`);
    if ((goalPlan?.landed ?? null) === null) awaiting.push(goal);
  }
  return awaiting;
}

/** What keeps the wave from being removed, each as a person reads it; empty: it may go. `waves`: every open wave the caller read. */
export async function removalBlockers(fold: WaveFold, waves: readonly WaveFile[]): Promise<string[]> {
  const linkedWaves = (await wavesLinkedTo(fold, waves)).filter((linked) => !servesGoals(linked));
  const waitingWaves = linkedWaves.filter((linked) => !linked.started || fold.stage !== "merged");
  const goals = await goalsAwaiting(fold, waves);
  return [
    ...waitingWaves.map((linked) => `wave ${linked.tag} (${short(linked.id)}, ${linked.stage}) comes after it: cancel or remove that first`),
    ...goals.map((goal) => `goal ${goal.id} of plan ${String(goal.plan_name)}, which has not landed, links to its goal: remove that link first`),
  ];
}
