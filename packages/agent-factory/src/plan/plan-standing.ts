/**
 * The standing of a brainstorm's plans: whether each is a draft, is parked, waits, may start, runs, landed, was cancelled
 * or is stuck, and why (contract work-graph, the states of a plan). The one place that decides it: the start, the notes and
 * every answer read it here.
 * - A plan has started once its record names a store; a dependency is fulfilled once every store of it recorded a
 *   landing, also when a later wave reopened it
 * - A leftover store (never landed, without a wave and without a specification of the plan, e.g. after its last one
 *   moved to another plan) is not waited for once another store landed: the landing (`plan-stage.ts`) skips it too
 * - A store still to land whose repository folder is gone makes the plan stuck, whatever else of the plan runs: no
 *   work can make it land. Any other obstacle counts only while no wave is open and no architect is at work
 * - A failed landing counts only while no wave of the plan ended after it: a later end lands the plan again, as in
 *   `landFinishedPlan` (`plan-stage.ts`)
 * - A specification without any wave does not make a plan stuck: its wave is declared once another repository's
 *   architect or landing is through. A store without waves whose latest architect turn failed does: only the
 *   plan's next approval run (`startApprovedPlan`) begins a new one. So does one whose architect was cut off
 *   `MAX_CUT_OFF_TURNS` times in a row; before that the due plans' sweep (`plan-due.ts`) starts it again
 * - An architect is at work while its runner lives, and from being asked for until its first turn begins; a failed turn
 *   or one whose runner died is not
 * - Links form no loop (`plan-links.ts` refuses one), which the walk along them relies on
 * Reads the plan stores (`plan-state.ts`), their architect turns (`architect.ts`) and what refuses a start
 * (`plan-startable.ts`); writes nothing.
 */
import { existsSync } from "node:fs";
import type { Item } from "memory-store";
import type { BrainstormLook, PlanState, WorkLink, WorkState } from "../answers.ts";
import { readJob } from "../base/job.ts";
import { FactoryError } from "../base/util.ts";
import { waveFinal, type WaveFile } from "../wave/wave-record.ts";
import { listWaves } from "../wave/wave-store.ts";
import { architectJob, cutOffTurns, MAX_CUT_OFF_TURNS } from "./architect.ts";
import type { Brainstorm } from "./brainstorm.ts";
import type { PlanStatus } from "./brainstorm-graph.ts";
import { planLinksOf, type PlanLink } from "./plan-links.ts";
import { approvedSpecifications, requireStartable, storeOf } from "./plan-startable.ts";
import { readPlanState } from "./plan-state.ts";
import { isConflictWaveOpen, isLandedWith, isPlanWorkCancelled, lastEndedWave, specificationRepo } from "./plan-store.ts";

/** `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans. */
export type PlanStanding = { state: WorkState; why: string | null; after: WorkLink[]; isStarted: boolean };
type Judgement = Pick<PlanStanding, "state" | "why">;
type WavesOfStore = ReadonlyMap<string, WaveFile[]>;
/** A plan with the stores its record names and its specifications in every repository. */
type PlanParts = { planName: string; stores: readonly string[]; specifications: readonly Item[] };

const storesOf = (plan: Item) => plan.factory_plans as string[];

/** The waves of every store the plan records of `look` name, whatever their age or stage, by store. */
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, WaveFile[]>> {
  const stores = new Set(look.logs.plan.items.flatMap(storesOf));
  return new Map(await Promise.all([...stores].map(async (store) => [store, await listWaves({ plan: store })] as const)));
}

/** The stores the plan's specifications belong to; a repository that is gone counts by its recorded path. */
async function specificationStores(brainstorm: Brainstorm, { planName, specifications }: PlanParts): Promise<Set<string>> {
  const recordedRepo = (item: Item) => String(item.repo) || brainstorm.repo;
  const repos = await Promise.all(specifications.map((item) => specificationRepo(brainstorm, item).catch(() => recordedRepo(item))));
  return new Set(repos.map((repo) => storeOf(repo, planName)));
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
export function standingLandingFailure(states: readonly (PlanState | null)[], waves: WaveFile[]): PlanState["landingFailure"] | undefined {
  const lastEndedAt = lastEndedWave(waves)?.fold.spent.since ?? "";
  return states.map((state) => state?.landingFailure ?? null).find((failure) => failure !== null && failure.at >= lastEndedAt);
}

/** The specifications that have waves, none of them merged. */
function unmergedSpecifications(waves: WaveFile[], specificationIds: readonly string[]): string[] {
  const servedBy = (served: WaveFile[]) => new Set(served.flatMap((wave) => wave.fold.specifications ?? []));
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

/** Why a started plan that is neither landed nor cancelled cannot land by itself; null while it can. */
async function landingObstacle(brainstorm: Brainstorm, plan: PlanParts, isArchitectAskedFor: boolean, wavesOfStore: WavesOfStore): Promise<string | null> {
  const { stores } = plan;
  const leftovers = await leftoverStores(brainstorm, plan, wavesOfStore);
  const landed = await landedStores(stores, wavesOfStore);
  const storesToLand = stores.filter((store) => !landed.has(store) && !leftovers.has(store));
  const statesToLand = await Promise.all(storesToLand.map(readPlanState));
  const unreachable = statesToLand.find((state) => state !== null && !existsSync(state.repo));
  if (unreachable) return `${unreachable.plan} cannot land: its repository ${unreachable.repo} no longer exists`;

  const waves = stores.flatMap((store) => wavesOfStore.get(store)!);
  const isWaveOpen = waves.some((wave) => !waveFinal(wave.fold.stage));
  if (isWaveOpen) return null;
  // The approval starts no architect for a leftover store.
  const architectsAtWork = await Promise.all(stores.map((store) => isArchitectAtWork(store, isArchitectAskedFor && !leftovers.has(store))));
  if (architectsAtWork.some(Boolean)) return null;

  const failure = standingLandingFailure(statesToLand, waves);
  if (failure) return `its landing failed: ${failure.reason}`;
  const unmergedIds = unmergedSpecifications(waves, plan.specifications.map((item) => item.id));
  if (unmergedIds.length > 0) return `no wave of it is open, but ${unmergedIds.join(", ")} has no merged wave`;
  const storesWithoutWaves = storesToLand.filter((store) => wavesOfStore.get(store)!.length === 0);
  const architectObstacles = await Promise.all(storesWithoutWaves.map(architectObstacle));
  return architectObstacles.find((obstacle) => obstacle !== null) ?? null;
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
  const plans = new Map(look.logs.plan.items.map((plan) => [plan.id, plan as Item]));
  const standings = new Map<string, Promise<PlanStanding>>();

  const standingOf = (plan: Item): Promise<PlanStanding> => {
    const known = standings.get(plan.id);
    if (known !== undefined) return known;
    const standing = judgePlan(plan);
    standings.set(plan.id, standing);
    return standing;
  };

  const partsOf = (plan: Item): PlanParts => {
    const planName = String(plan.plan_name);
    const specifications = look.logs.specification.items.filter((item) => item.plan_name === planName);
    return { planName, stores: storesOf(plan), specifications };
  };

  const hasLanded = async (plan: Item): Promise<boolean> => {
    const parts = partsOf(plan);
    const states = await Promise.all(parts.stores.map(readPlanState));
    const landed = new Set(parts.stores.filter((_, index) => states[index]?.landed != null));
    return isLandedAsWhole(parts.stores, landed, await leftoverStores(brainstorm, parts, wavesOfStore));
  };

  const judgePlan = async (plan: Item): Promise<PlanStanding> => {
    const links = planLinksOf(plan);
    const liveLinks = links.filter((link) => plans.has(link.id));
    const after = await Promise.all(liveLinks.map(async (link) => ({ ...link, fulfilled: await hasLanded(plans.get(link.id)!) })));
    const isStarted = storesOf(plan).length > 0;
    const judgement = isStarted ? await judgeStarted(plan) : await judgeUnstarted(plan, links, after);
    return { ...judgement, after, isStarted };
  };

  const judgeStarted = async (plan: Item): Promise<Judgement> => {
    const parts = partsOf(plan);
    const status = await planStatusOf(brainstorm, parts, wavesOfStore);
    if (status === "landed") return { state: "done", why: null };
    if (status === "cancelled") return { state: "cancelled", why: null };
    const obstacle = await landingObstacle(brainstorm, parts, plan.architect === "yes", wavesOfStore);
    return { state: obstacle === null ? "running" : "stuck", why: obstacle };
  };

  const judgeUnstarted = async (plan: Item, links: PlanLink[], after: WorkLink[]): Promise<Judgement> => {
    if (plan.approved !== "yes") return { state: plan.parked === "yes" ? "parked" : "draft", why: null };
    const deletedIds = links.map((link) => link.id).filter((id) => !plans.has(id));
    if (deletedIds.length > 0) return { state: "stuck", why: `it waits for ${deletedIds.join(", ")}, which was deleted: change its links` };
    const unfulfilled = after.filter((link) => !link.fulfilled).map((link) => plans.get(link.id)!);
    if (unfulfilled.length > 0) return judgeWaiting(unfulfilled);
    const refusal = await startRefusal(brainstorm, String(plan.plan_name));
    return { state: refusal === null ? "ready" : "stuck", why: refusal };
  };

  const judgeWaiting = async (dependencies: Item[]): Promise<Judgement> => {
    const awaited = await Promise.all(dependencies.map(async (plan) => ({ name: `${plan.id} (${plan.plan_name})`, state: (await standingOf(plan)).state })));
    const blockers = awaited.filter(({ state }) => state === "cancelled" || state === "stuck");
    if (blockers.length > 0) return { state: "stuck", why: `it waits for ${blockers.map(({ name, state }) => `${name}, which is ${state}`).join("; ")}` };
    const notes: Partial<Record<WorkState, string>> = { draft: ", which needs approval", parked: ", which is parked" };
    const named = awaited.map(({ name, state }) => `${name}${notes[state] ?? ""}`);
    return { state: "waiting", why: `it waits for ${named.join("; ")}` };
  };

  const entries = [...plans].map(async ([id, plan]) => [id, await standingOf(plan)] as const);
  return new Map(await Promise.all(entries));
}
