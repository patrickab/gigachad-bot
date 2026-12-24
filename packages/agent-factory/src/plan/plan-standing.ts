/**
 * The standing of a brainstorm's plans: whether each is a draft, waits, may start, runs, landed, was cancelled or is
 * stuck, and why (contract work-graph, the states of a plan). The one place that decides it: the start, the notes and
 * every answer read it here.
 * - A plan has started once its record names a store; a dependency is fulfilled once every store of it recorded a
 *   landing, also when a later wave reopened it
 * - A failed landing counts only while no wave of the plan ended after it: a later end lands the plan again, as in
 *   `landFinishedPlan` (`plan-stage.ts`)
 * - A specification without any wave does not make a plan stuck: its wave is declared once another repository's
 *   architect or landing is through. A store without waves whose latest architect turn failed does: only the
 *   plan's next approval run (`startApprovedPlan`) begins a new one
 * - Links form no loop (`plan-links.ts` refuses one), which the walk along them relies on
 * Reads the plan stores (`plan-state.ts`), their architect turns (`architect.ts`) and what refuses a start
 * (`plan-startable.ts`); writes nothing.
 */
import type { Item } from "memory-store";
import type { BrainstormLook, PlanState, WorkLink, WorkState } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { waveFinal, type WaveFile } from "../wave/wave-record.ts";
import { listWaves } from "../wave/wave-store.ts";
import { readArchitectLog } from "./architect.ts";
import type { Brainstorm } from "./brainstorm.ts";
import type { PlanStatus } from "./brainstorm-graph.ts";
import { planLinksOf, type PlanLink } from "./plan-links.ts";
import { approvedSpecifications, requireStartable } from "./plan-startable.ts";
import { readPlanState } from "./plan-state.ts";
import { isLandedWith, lastEndedWave } from "./plan-store.ts";

/** `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans. */
export type PlanStanding = { state: WorkState; why: string | null; after: WorkLink[]; isStarted: boolean };
type Judgement = Pick<PlanStanding, "state" | "why">;
type WavesOfStore = ReadonlyMap<string, WaveFile[]>;

const storesOf = (plan: Item) => plan.factory_plans as string[];

/** The waves of every store the plan records of `look` name, whatever their age or stage, by store. */
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, WaveFile[]>> {
  const stores = new Set(look.logs.plan.items.flatMap(storesOf));
  return new Map(await Promise.all([...stores].map(async (store) => [store, await listWaves({ plan: store })] as const)));
}

/** A plan's status from its `stores`, each with its waves in `wavesOfStore`. */
export async function planStatusOf(stores: readonly string[], wavesOfStore: WavesOfStore): Promise<PlanStatus> {
  if (stores.length === 0) return "planned";
  const isStoreLanded = await Promise.all(stores.map(async (store) => isLandedWith(await readPlanState(store), wavesOfStore.get(store)!)));
  if (isStoreLanded.every(Boolean)) return "landed";
  const isStoreAbandoned = (store: string, index: number) => {
    const waves = wavesOfStore.get(store)!;
    return !isStoreLanded[index] && waves.length > 0 && waves.every((wave) => wave.fold.stage === "cancelled");
  };
  return stores.every(isStoreAbandoned) ? "cancelled" : "building";
}

/** The failed landing no later wave end made obsolete; undefined when there is none. */
function standingLandingFailure(states: readonly (PlanState | null)[], waves: WaveFile[]): PlanState["landingFailure"] | undefined {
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

/** The error of the store's latest architect turn; null when it did not fail or a new turn has begun. */
async function architectFailure(store: string): Promise<string | null> {
  const latestEvent = (await readArchitectLog(store)).at(-1);
  return latestEvent?.kind === "end" && latestEvent.state === "failed" ? latestEvent.error : null;
}

/** Why a started plan that is neither landed nor cancelled cannot land by itself; null while it can. */
async function landingObstacle(stores: readonly string[], wavesOfStore: WavesOfStore, specificationIds: readonly string[]): Promise<string | null> {
  const waves = stores.flatMap((store) => wavesOfStore.get(store)!);
  const isWaveOpen = waves.some((wave) => !waveFinal(wave.fold.stage));
  if (isWaveOpen) return null;
  const failure = standingLandingFailure(await Promise.all(stores.map(readPlanState)), waves);
  if (failure) return `its landing failed: ${failure.reason}`;
  const unmergedIds = unmergedSpecifications(waves, specificationIds);
  if (unmergedIds.length > 0) return `no wave of it is open, but ${unmergedIds.join(", ")} has no merged wave`;
  const storesWithoutWaves = stores.filter((store) => wavesOfStore.get(store)!.length === 0);
  const architectErrors = await Promise.all(storesWithoutWaves.map(architectFailure));
  const architectError = architectErrors.find((error) => error !== null);
  return architectError === undefined ? null : `its architect failed: ${architectError}`;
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

  const hasLanded = async (plan: Item): Promise<boolean> => {
    const states = await Promise.all(storesOf(plan).map(readPlanState));
    return states.length > 0 && states.every((state) => state !== null && state.landed !== null);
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
    const stores = storesOf(plan);
    const status = await planStatusOf(stores, wavesOfStore);
    if (status === "landed") return { state: "done", why: null };
    if (status === "cancelled") return { state: "cancelled", why: null };
    const specifications = look.logs.specification.items.filter((item) => item.plan_name === plan.plan_name);
    const obstacle = await landingObstacle(stores, wavesOfStore, specifications.map((item) => item.id));
    return { state: obstacle === null ? "running" : "stuck", why: obstacle };
  };

  const judgeUnstarted = async (plan: Item, links: PlanLink[], after: WorkLink[]): Promise<Judgement> => {
    if (plan.approved !== "yes") return { state: "draft", why: null };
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
    const named = awaited.map(({ name, state }) => (state === "draft" ? `${name}, which needs approval` : name));
    return { state: "waiting", why: `it waits for ${named.join("; ")}` };
  };

  const entries = [...plans].map(async ([id, plan]) => [id, await standingOf(plan)] as const);
  return new Map(await Promise.all(entries));
}
