/**
 * The standing of a brainstorm's plans: whether each is a draft, is parked, waits, may start, runs, landed, was cancelled
 * or is stuck, and why, as a sentence and as a cause (contracts work-graph, work-graph-answer). The one place that decides it: the start, the notes and
 * every answer read it here.
 * - A plan has started once its record names a store. No other plan holds its start back: an approved one is `ready` or
 *   its start refused
 * - What a started plan waits for follows from its goals' links (`wave-links.ts`): it is `waiting` while they alone hold
 *   it back, `stuck` when an upstream that does was cancelled, deleted or has a blocked wave. As soon as one of its waves
 *   may go on it is `running` again, which the due plans' sweep (`plan-due.ts`) relies on to land it
 * - It is `stuck` too once a wave of it stands still or is blocked and nothing else of it goes on. A wave whose
 *   orchestrator is still to be told of its standstill, or to rule on its block, counts as at work
 * - A link to another plan (`after`) is fulfilled once it no longer holds back the landing; of a landed plan every one is
 * - A leftover store (never landed, without a wave and without a specification of the plan, e.g. after its last one
 *   moved to another plan) is not waited for once another store landed: the landing (`plan-stage.ts`) skips it too
 * - A store still to land whose repository folder is gone makes the plan stuck, whatever else of the plan runs: no
 *   work can make it land. Any other obstacle counts only while no wave is open and no architect is at work
 * - A failed landing counts only while no wave of the plan ended after it: a later end lands the plan again, as in
 *   `landFinishedPlan` (`plan-stage.ts`)
 * - A specification without any wave does not make a plan stuck by itself: its wave is declared once its store's
 *   architect is through and its upstreams in other repositories merged. A store without waves whose latest architect turn failed does: only the
 *   plan's next approval run (`startApprovedPlan`) begins a new one. So does one whose architect was cut off
 *   `MAX_CUT_OFF_TURNS` times in a row; before that the due plans' sweep (`plan-due.ts`) starts it again
 * - An architect is at work while its runner lives, and from being asked for until its first turn begins; a failed turn
 *   or one whose runner died is not
 * Reads the plan stores (`plan-state.ts`), their architect turns (`architect.ts`), what refuses a start
 * (`plan-startable.ts`) and the upstreams of goals and waves (`wave-links.ts`), judged by `wave-graph/waiting.ts`; writes nothing.
 */
import { existsSync } from "node:fs";
import type { Item } from "memory-store";
import type { BrainstormLook, PlanState, WorkLink } from "../answers.ts";
import { readJob } from "../base/job.ts";
import { FactoryError } from "../base/util.ts";
import { goalLinksOf, linksByGoal } from "../wave-graph/goal-links.ts";
import { currentWave, distinctUpstreams, upstreamsHolding } from "../wave-graph/upstreams.ts";
import { judgeHeldPlan, rootUpstreams, stuckBy, unheld, type PlanJudgement } from "../wave-graph/waiting.ts";
import { waveUpstreams, type WaveUpstream } from "../wave/wave-links.ts";
import { openOrchestratorQuestion } from "../wave/wave-questions.ts";
import { awaitsWaveRuling, waveFinal, type FoldedWave } from "../wave/wave-record.ts";
import { listWaves, listWavesByStore, readWave } from "../wave/wave-store.ts";
import { isOpenTask, standstillOf } from "../wave/wave-tasks.ts";
import { lookWave, waveTaskViews } from "../wave/wave-views.ts";
import { architectJob, architectPending, cutOffTurns, MAX_CUT_OFF_TURNS } from "./architect.ts";
import type { Brainstorm } from "./brainstorm.ts";
import type { PlanStatus } from "./brainstorm-graph.ts";
import { approvedSpecifications, goalUpstreams, holdingDeclaration, requireStartable, storeOf, storeTarget, type GoalUpstreams } from "./plan-startable.ts";
import { readPlanState } from "./plan-state.ts";
import { isConflictWaveOpen, isLandedWith, isPlanWorkCancelled, lastEndedWave, specificationRepo } from "./plan-store.ts";

/**
 * `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: the live plans its goals link to.
 * `waitsFor`: the waves it waits for, also those of stores no plan record of the brainstorm names.
 */
export type PlanStanding = PlanJudgement & { after: WorkLink[]; isStarted: boolean };
type WavesOfStore = ReadonlyMap<string, FoldedWave[]>;
/** A plan with the stores its record names and its specifications in every repository. */
type PlanParts = { planName: string; stores: readonly string[]; specifications: readonly Item[] };

/** A goal of a plan: the store it belongs to, whether a wave serves it, also a cancelled one, and what it waits for. */
type PlanGoal = { id: string; store: string; hasWave: boolean; upstreams: GoalUpstreams };

const storesOf = (plan: Item) => plan.factory_plans as string[];
const planParts = (plan: Item, specifications: readonly Item[]): PlanParts => ({ planName: String(plan.plan_name), stores: storesOf(plan), specifications });

/** The waves of every store the plan records of `look` name, whatever their age or stage, by store; their events are not read. */
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, FoldedWave[]>> {
  return listWavesByStore(new Set(look.logs.plan.items.flatMap(storesOf)));
}

/** The stores the plan's specifications belong to; a repository that is gone counts by its recorded path. */
async function specificationStores(brainstorm: Brainstorm, { planName, specifications }: PlanParts): Promise<Set<string>> {
  const repos = await Promise.all(specifications.map((item) => recordedRepo(brainstorm, item)));
  return new Set(repos.map((repo) => storeOf(repo, planName)));
}

/** The repository of a specification; one that is gone counts by its recorded path. */
function recordedRepo(brainstorm: Brainstorm, item: Item): Promise<string> {
  return specificationRepo(brainstorm, item).catch(() => String(item.repo) || brainstorm.repo);
}

type RecordedRepo = (item: Item) => Promise<string>;

/** `recordedRepo` that asks git once per repository the records name. */
export function recordedReposOnce(brainstorm: Brainstorm): RecordedRepo {
  const repos = new Map<string, Promise<string>>();
  return (item) => {
    const path = String(item.repo);
    const repo = repos.get(path) ?? recordedRepo(brainstorm, item);
    repos.set(path, repo);
    return repo;
  };
}

/** The plan's stores that never landed and have neither a wave nor a specification of it: nothing will land them. */
async function leftoverStores(brainstorm: Brainstorm, plan: PlanParts, wavesOfStore: WavesOfStore): Promise<Set<string>> {
  const storesWithoutWaves = plan.stores.filter((store) => wavesOfStore.get(store)!.length === 0);
  const states = await Promise.all(storesWithoutWaves.map(readPlanState));
  const candidates = storesWithoutWaves.filter((_, index) => states[index]?.landed == null);
  // Resolving the repositories runs git per specification.
  if (candidates.length === 0) return new Set();
  const specified = await specificationStores(brainstorm, plan);
  return new Set(candidates.filter((store) => !specified.has(store)));
}

/** Whether a store of the plan landed and each other one did too or is a leftover. */
function isLandedAsWhole(stores: readonly string[], landed: ReadonlySet<string>, leftovers: ReadonlySet<string>): boolean {
  return landed.size > 0 && stores.every((store) => landed.has(store) || leftovers.has(store));
}

/** Whether the work of the plan `record` landed once, also when a later wave reopened it. */
export async function hasEverLanded(brainstorm: Brainstorm, record: Item, specifications: readonly Item[]): Promise<boolean> {
  const plan = planParts(record, specifications);
  const wavesOfStore = new Map(await Promise.all(plan.stores.map(async (store) => [store, await listWaves({ plan: store })] as const)));
  const states = await Promise.all(plan.stores.map(readPlanState));
  const landed = new Set(plan.stores.filter((_, index) => states[index]?.landed != null));
  return isLandedAsWhole(plan.stores, landed, await leftoverStores(brainstorm, plan, wavesOfStore));
}

/** The `stores` that landed and were not reopened by a later wave. */
async function landedStores(stores: readonly string[], wavesOfStore: WavesOfStore): Promise<Set<string>> {
  const states = await Promise.all(stores.map(readPlanState));
  return new Set(stores.filter((store, index) => isLandedWith(states[index], wavesOfStore.get(store)!)));
}

/** The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`. */
export async function planStatusOf(brainstorm: Brainstorm, plan: PlanParts, wavesOfStore: WavesOfStore): Promise<PlanStatus> {
  const { stores } = plan;
  if (stores.length === 0) return "planned";
  const landed = await landedStores(stores, wavesOfStore);
  if (isLandedAsWhole(stores, landed, await leftoverStores(brainstorm, plan, wavesOfStore))) return "landed";
  const isStoreAbandoned = (store: string) => {
    const waves = wavesOfStore.get(store)!;
    const isCancelled = isPlanWorkCancelled(waves) && !waves.some(isConflictWaveOpen);
    return !landed.has(store) && waves.length > 0 && isCancelled;
  };
  return stores.every(isStoreAbandoned) ? "cancelled" : "building";
}

/** The failed landing no later wave end made obsolete; undefined when there is none. */
export function standingLandingFailure(states: readonly (PlanState | null)[], waves: FoldedWave[]): PlanState["landingFailure"] | undefined {
  const lastEndedAt = lastEndedWave(waves)?.fold.spent.since ?? "";
  return states.map((state) => state?.landingFailure ?? null).find((failure) => failure !== null && failure.at >= lastEndedAt);
}

/** The specifications that have waves, none of them merged. */
function unmergedSpecifications(waves: FoldedWave[], specificationIds: readonly string[]): string[] {
  const servedBy = (served: FoldedWave[]) => new Set(served.flatMap((wave) => wave.fold.specifications ?? []));
  const idsWithWave = servedBy(waves);
  const mergedIds = servedBy(waves.filter((wave) => wave.fold.stage === "merged"));
  return specificationIds.filter((id) => idsWithWave.has(id) && !mergedIds.has(id));
}

/** Why the store's architect does not go on by itself: its latest turn failed, or too many in a row were cut off; else null. */
async function architectObstacle(store: string): Promise<string | null> {
  const job = await readJob(architectJob, store);
  const cutOffCount = cutOffTurns(job);
  if (cutOffCount >= MAX_CUT_OFF_TURNS) return `its architect was cut off ${cutOffCount} times in a row, its process died before the turn ended; plans.start with this plan starts another turn`;
  const latestEvent = job.record.at(-1);
  return latestEvent?.kind === "end" && latestEvent.state === "failed" ? `its architect failed: ${latestEvent.error}` : null;
}

/** Whether the store's architect has a living runner, or `isAskedFor` and has not begun its first turn. */
async function isArchitectAtWork(store: string, isAskedFor: boolean): Promise<boolean> {
  const { state, record: events } = await readJob(architectJob, store);
  const isBeforeFirstTurn = !events.some((event) => event.kind === "turn");
  return state === "running" || (isAskedFor && isBeforeFirstTurn);
}

/** The judgement of a started plan, neither landed nor cancelled, that cannot land by itself; null while it can. */
async function landingObstacle(brainstorm: Brainstorm, plan: PlanParts, isArchitectAskedFor: boolean, wavesOfStore: WavesOfStore): Promise<PlanJudgement | null> {
  const { stores } = plan;
  const leftovers = await leftoverStores(brainstorm, plan, wavesOfStore);
  const landed = await landedStores(stores, wavesOfStore);
  const storesToLand = stores.filter((store) => !landed.has(store) && !leftovers.has(store));
  const statesToLand = await Promise.all(storesToLand.map(readPlanState));
  const unreachable = statesToLand.find((state) => state !== null && !existsSync(state.repo));
  if (unreachable) return stuckBy("repository_missing", `${unreachable.plan} cannot land: its repository ${unreachable.repo} no longer exists`);

  const waves = stores.flatMap((store) => wavesOfStore.get(store)!);
  const isWaveOpen = waves.some((wave) => !waveFinal(wave.fold.stage));
  if (isWaveOpen) return null;
  // The approval starts no architect for a leftover store.
  const architectsAtWork = await Promise.all(stores.map((store) => isArchitectAtWork(store, isArchitectAskedFor && !leftovers.has(store))));
  if (architectsAtWork.some(Boolean)) return null;

  const failure = standingLandingFailure(statesToLand, waves);
  if (failure) return stuckBy("landing_failed", `its landing failed: ${failure.reason}`);
  const unmergedIds = unmergedSpecifications(waves, plan.specifications.map((item) => item.id));
  if (unmergedIds.length > 0) {
    const folds = waves.map((wave) => wave.fold);
    const cancelledIds = new Set(unmergedIds.map((id) => currentWave(id, folds)!.id));
    return stuckBy("child_cancelled", `no wave of it is open, but ${unmergedIds.join(", ")} has no merged wave`, [...cancelledIds]);
  }
  const storesWithoutWaves = storesToLand.filter((store) => wavesOfStore.get(store)!.length === 0);
  const architectObstacles = await Promise.all(storesWithoutWaves.map(architectObstacle));
  const architectFailure = architectObstacles.find((obstacle) => obstacle !== null);
  return architectFailure === undefined ? null : stuckBy("architect_failed", architectFailure);
}

/** The plan's store in `repo` as the plan's start will declare it, for what its goals wait for before that. */
async function storeBeforeStart(brainstorm: Brainstorm, plan: Item, repo: string): Promise<PlanState> {
  const planName = String(plan.plan_name);
  // Without a branch checked out the start is refused, and no branch holds anything yet.
  const target = await storeTarget({ brainstormRepo: brainstorm.repo, plan }, repo).catch(() => "");
  return { plan: storeOf(repo, planName), planName, repo, branch: planName, worktree: "", target, brainstormRepo: brainstorm.repo, origin: null, stage: "open", landed: null, landingFailure: null, minorsWaves: [] };
}

/** The goals of the plan `record` with what each waits for; none of a repository that is gone. `all`: every live specification. */
async function planGoals(brainstorm: Brainstorm, record: Item, { planName, specifications }: PlanParts, all: readonly Item[], wavesOfStore: WavesOfStore, repoOf: RecordedRepo): Promise<PlanGoal[]> {
  const repos = await Promise.all(specifications.map(repoOf));
  const goalsByRepo = Map.groupBy(specifications, (_, index) => repos[index]!);
  const goalLinks = linksByGoal(all);
  const goals: PlanGoal[] = [];
  for (const [repo, items] of goalsByRepo) {
    if (!existsSync(repo)) continue;
    const store = storeOf(repo, planName);
    const servedIds = new Set((wavesOfStore.get(store) ?? []).flatMap((wave) => wave.fold.specifications ?? []));
    const state = (await readPlanState(store)) ?? (await storeBeforeStart(brainstorm, record, repo));
    const upstreams = await goalUpstreams(state, items.map((item) => item.id), goalLinks);
    goals.push(...items.map(({ id }) => ({ id, store, hasWave: servedIds.has(id), upstreams: upstreams.get(id)! })));
  }
  return goals;
}

/** What keeps an open wave: `holding`, the upstreams of its next step, or `standstill`, why it stands still until somebody acts. Neither: it is at work or may go on. */
type WaveHold = { holding: WaveUpstream[]; standstill: { waveId: string; text: string } | null };
const AT_WORK: WaveHold = { holding: [], standstill: null };
const isAtWork = ({ holding, standstill }: WaveHold): boolean => holding.length === 0 && standstill === null;

async function waveHold({ fold }: FoldedWave, waves: readonly FoldedWave[]): Promise<WaveHold> {
  const { stage, tag } = fold;
  const standingStill = (text: string): WaveHold => ({ ...AT_WORK, standstill: { waveId: fold.id, text } });
  if (stage === "queued") return { ...AT_WORK, holding: upstreamsHolding("start", await waveUpstreams(fold, waves)) };
  if (stage === "blocked") {
    const { events } = await readWave(fold.id);
    if (awaitsWaveRuling(stage, fold.goal !== undefined, events)) return AT_WORK;
    return standingStill(`wave ${tag} is blocked: ${fold.detail ?? fold.reason ?? "no reason is recorded"}`);
  }
  if (stage !== "building" && stage !== "orchestrating") return AT_WORK;

  const { events } = await readWave(fold.id);
  const { states, views } = await waveTaskViews(fold);
  if (standstillOf(fold, states, views, openOrchestratorQuestion(events) !== null) !== null) {
    // Only the wave's look, too dear for every wave at work, knows whether its orchestrator is at a turn or still to be told.
    const { view } = await lookWave(fold.id);
    return view.stuck && view.standstill ? standingStill(`wave ${tag} stands still: ${view.standstill.reason}`) : AT_WORK;
  }
  // A built wave stays at the stage of its work until its upstreams merged; only then is it reviewed.
  const isAwaitingReview = fold.isBuilt && !fold.tasks.some((task) => isOpenTask(task, states));
  return isAwaitingReview ? { ...AT_WORK, holding: upstreamsHolding("merge", await waveUpstreams(fold, waves)) } : AT_WORK;
}

/**
 * The judgement of a started plan without another obstacle: `running` while anything of it is at work or may go on.
 * Else its waves that stand still make it `stuck`; without one, links alone hold it back: the start or merge of its
 * waves, the declaration of the others, or its landing.
 */
async function judgeOpenPlan({ planName, stores }: PlanParts, goals: readonly PlanGoal[], isArchitectAskedFor: boolean, wavesOfStore: WavesOfStore): Promise<PlanJudgement> {
  const running = unheld("running");
  const openWaves = stores.flatMap((store) => wavesOfStore.get(store)!).filter((wave) => !waveFinal(wave.fold.stage));
  const goalsWithoutWave = goals.filter((goal) => !goal.hasWave);
  const isLandingNext = openWaves.length === 0 && goalsWithoutWave.length === 0;
  if (isLandingNext) {
    const holdingLanding = distinctUpstreams(upstreamsHolding("land", goals.flatMap((goal) => goal.upstreams.linked)));
    return holdingLanding.length === 0 ? running : judgeHeldPlan(holdingLanding);
  }

  const allWaves = [...wavesOfStore.values()].flat();
  const waveHolds = await Promise.all(openWaves.map((wave) => waveHold(wave, allWaves)));
  const declarationHolds = goalsWithoutWave.map((goal) => holdingDeclaration(goal.upstreams));
  const mayGoOn = waveHolds.some(isAtWork) || declarationHolds.some((holding) => holding.length === 0);
  if (mayGoOn) return running;
  const architectsAtWork = await Promise.all(stores.map((store) => isArchitectAtWork(store, isArchitectAskedFor)));
  if (architectsAtWork.includes(true)) return running;

  const standstills = waveHolds.flatMap(({ standstill }) => standstill ?? []);
  if (standstills.length > 0) return stuckBy("child_stuck", standstills.map(({ text }) => text).join("; "), standstills.map(({ waveId }) => waveId));
  return judgeHeldPlan(rootUpstreams(planName, [...waveHolds.flatMap(({ holding }) => holding), ...declarationHolds.flat()]));
}

/** Whether a goal of the started plan may get the wave it lacks now: its store needs no architect turn and nothing in another repository holds it back. */
export async function hasDeclarableGoal(brainstorm: Brainstorm, look: BrainstormLook, record: Item, wavesOfStore: WavesOfStore): Promise<boolean> {
  const all = look.logs.specification.items;
  const parts = planParts(record, all.filter((item) => item.plan_name === record.plan_name));
  const goals = await planGoals(brainstorm, record, parts, all, wavesOfStore, recordedReposOnce(brainstorm));
  const declarable = goals.filter((goal) => !goal.hasWave && holdingDeclaration(goal.upstreams).length === 0);
  const areArchitectsPending = await Promise.all([...new Set(declarable.map((goal) => goal.store))].map(architectPending));
  return areArchitectsPending.includes(false);
}

/** Why the start of the approved plan `planName` is refused; null when it may start. */
async function startRefusal(brainstorm: Brainstorm, planName: string): Promise<string | null> {
  try {
    const approved = await approvedSpecifications(brainstorm, planName);
    if (approved !== null) await requireStartable(planName, approved);
    return null;
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    return error.message;
  }
}

/**
 * The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of
 * every store the records name (`planStoreWaves`).
 */
export async function planStandings(brainstorm: Brainstorm, look: BrainstormLook, wavesOfStore: WavesOfStore): Promise<Map<string, PlanStanding>> {
  const specifications: readonly Item[] = look.logs.specification.items;
  const partsOf = (plan: Item): PlanParts => planParts(plan, specifications.filter((item) => item.plan_name === plan.plan_name));
  const repoOf = recordedReposOnce(brainstorm);

  const judgePlan = async (plan: Item): Promise<PlanStanding> => {
    const parts = partsOf(plan);
    const isStarted = parts.stores.length > 0;
    const status = await planStatusOf(brainstorm, parts, wavesOfStore);
    if (status === "landed") return { ...unheld("done"), after: landedLinks(parts), isStarted };
    const goals = await planGoals(brainstorm, plan, parts, specifications, wavesOfStore, repoOf);
    const judgement = isStarted ? await judgeStarted(plan, parts, status, goals) : await judgeUnstarted(plan);
    return { ...judgement, after: planLinks(parts.planName, goals), isStarted };
  };

  const planIdOf = (planName: string | null) => look.logs.plan.items.find((plan) => plan.plan_name === planName)?.id;

  /** The links of a landed plan to other plans: each is fulfilled, so no wave is looked at. */
  const landedLinks = ({ planName, specifications: goals }: PlanParts): WorkLink[] => {
    const planNameOfGoal = new Map(specifications.map((item) => [item.id, String(item.plan_name)]));
    const links = goals.flatMap((goal) => goalLinksOf(goal, specifications));
    const linksByPlan = Map.groupBy(links, (link) => planNameOfGoal.get(link.id) ?? null);
    linksByPlan.delete(planName);
    return [...linksByPlan].flatMap(([name, [first]]) => {
      const id = planIdOf(name);
      return id === undefined ? [] : [{ id, reason: first!.reason, fulfilled: true }];
    });
  };

  /** The other plans the goals link to, each fulfilled once none of its goals holds the landing back. */
  const planLinks = (planName: string, goals: readonly PlanGoal[]): WorkLink[] => {
    const upstreamsByPlan = Map.groupBy(goals.flatMap((goal) => goal.upstreams.linked), (upstream) => upstream.planName);
    upstreamsByPlan.delete(planName);
    return [...upstreamsByPlan].flatMap(([name, upstreams]) => {
      const id = planIdOf(name);
      return id === undefined ? [] : [{ id, reason: upstreams[0]!.link.reason, fulfilled: upstreamsHolding("land", upstreams).length === 0 }];
    });
  };

  const judgeStarted = async (plan: Item, parts: PlanParts, status: PlanStatus, goals: readonly PlanGoal[]): Promise<PlanJudgement> => {
    if (status === "cancelled") return unheld("cancelled");
    const obstacle = await landingObstacle(brainstorm, parts, plan.architect === "yes", wavesOfStore);
    return obstacle ?? judgeOpenPlan(parts, goals, plan.architect === "yes", wavesOfStore);
  };

  const judgeUnstarted = async (plan: Item): Promise<PlanJudgement> => {
    if (plan.approved !== "yes") return unheld(plan.parked === "yes" ? "parked" : "draft");
    const refusal = await startRefusal(brainstorm, String(plan.plan_name));
    return refusal === null ? unheld("ready") : stuckBy("start_refused", refusal);
  };

  const entries = look.logs.plan.items.map(async (plan) => [plan.id, await judgePlan(plan)] as const);
  return new Map(await Promise.all(entries));
}
