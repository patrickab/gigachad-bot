/**
 * The wave runner's plan stage: after every final wave the plan's approval (dependents of other repositories may start
 * once this wave merged), then landing a finished plan store by store, then the start of the plans due since
 * (`plan-due.ts`), and the plan's document for the orchestrator. Run by the wave runner (`wave-runner.ts`), which hands down `callFactoryTool`
 * (actions/ lies above plan).
 * - A plan lands as a whole: only once every specification in every repository has a merged wave, then its stores in
 *   builds-on order (`planStoresInLandingOrder`)
 * - An interrupted landing (`unfinishedLanding`) is finished first, also of a store that counts as landed and while a
 *   later wave of the plan is open
 * - The plan's dependency checkouts are removed only once every store has landed (`isPlanLanded`), never from what
 *   `plans.finish` answers: a landing may pause between repositories
 * - The plan's open minor findings are fixed inside its waves (contract minors-carry, `plan-points.ts`): the landing
 *   declares and waits for no minors wave; what stays open lands open on the plan's list
 * - A landing that waits on uncommitted files of the target's checkout is poked by nothing: the runner of the wave that
 *   ran it keeps looking (`landFinishedPlan` answers true) instead of resting
 */
import { isPlanLanded, lastEndedWave, planStoresInLandingOrder, unfinishedLanding, wavesOfPlan } from "./plan-store.ts";
import { removePlanCheckouts } from "../base/dependency-checkouts.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { pokeDuePlans } from "./plan-due.ts";
import type { PlanState } from "../answers.ts";
import { readPlanState } from "./plan-state.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { waveFinal, type WaveFold } from "../wave/wave-record.ts";
import { noteToSupervisor, planNameOf, readWave } from "../wave/wave-store.ts";
import type { FactoryToolCall } from "../wave/wave-process.ts";
import type { PlanLanding } from "./plan-landing.ts";

/**
 * Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the
 * landing is still decided. The plan lands once every wave of each of its stores is final, one merged, and every
 * specification of the plan, in every repository, has a merged wave.
 * Landing: `plans.finish` lands each store not landed yet, in builds-on order, which notes its landing and runs the
 * approval again. A failure stops the sequence and reaches the supervisor as a note. A landing that waits for its
 * proof or declared the store's fix wave pauses it without a note: the proof's runner or the fix wave's final stage
 * pokes the plan stage again, which goes on from that store.
 * Once every store has landed, the plan's dependency checkouts are removed.
 * However the plan stands then, the brainstorm's due plans start: those behind it, or their owner is told they stay.
 * Answers whether a store's landing waits on uncommitted files of its target's checkout: nothing pokes it, the caller
 * tries again.
 */
export async function landFinishedPlan(fold: WaveFold, callTool: FactoryToolCall): Promise<boolean> {
  // A store without a plan log (a bare contracts store) has nothing to land.
  const plan = fold.plan === null ? null : await readPlanState(fold.plan);
  if (plan === null) return false;
  try {
    return await landPlanStores(plan, fold, callTool);
  } finally {
    await pokeDuePlans(plan.brainstormRepo, { env: process.env });
  }
}

/** `landFinishedPlan` for the plan the store `plan` belongs to, without the due plans. */
async function landPlanStores(plan: PlanState, fold: WaveFold, callTool: FactoryToolCall): Promise<boolean> {
  const origin = fold.origin ?? undefined;
  try {
    await startApprovedPlan(plan.brainstormRepo, planNameOf(plan.plan), { origin, env: process.env });
  } catch (error) {
    await noteToSupervisor(fold.id, `the approval of plan ${planNameOf(plan.plan)} failed: ${errorText(error)}`, null, "plan_failed");
  }
  const shares = await planStoresInLandingOrder(plan);
  for (const { store } of shares) {
    const isFinished = await finishInterruptedLanding(store, fold, callTool);
    if (!isFinished) return false;
  }
  const stores = await Promise.all(shares.map((share) => readPlanState(share.store)));
  const storeStates = stores.filter((store) => store !== null);
  // A store the approval has not made yet has no wave for its specifications.
  if (storeStates.length < shares.length) return false;
  const waves = (await Promise.all(storeStates.map(wavesOfPlan))).flat();
  const isEveryWaveFinal = waves.every((wave) => waveFinal(wave.fold.stage));
  const mergedWaves = waves.filter((wave) => wave.fold.stage === "merged");
  const merged = new Set(mergedWaves.flatMap((wave) => wave.declaration.specifications ?? []));
  const isEverySpecificationMerged = shares.every((share) => share.specifications.every((id) => merged.has(id)));
  if (!isEveryWaveFinal || mergedWaves.length === 0 || !isEverySpecificationMerged) return false;

  const unlanded: PlanState[] = [];
  for (const store of storeStates) if (!(await isPlanLanded(store.plan))) unlanded.push(store);
  // Once per plan end: a failed landing since the last wave ended means this end ran; an older one belongs to an earlier end.
  const lastEnded = lastEndedWave(waves);
  // No ended wave, no plan end to land.
  if (lastEnded === undefined) return false;
  const endedAt = lastEnded.fold.spent.since;
  const isEndHandled = unlanded.some((store) => store.landingFailure !== null && store.landingFailure.at >= endedAt);
  if (isEndHandled) return false;

  for (const store of unlanded) {
    let landing: PlanLanding;
    try {
      landing = await finishStore(store, fold, callTool);
    } catch (error) {
      await noteToSupervisor(fold.id, landingFailureText(store, error), null, "plan_failed");
      return false;
    }
    if (landing.checkoutCollides !== undefined) return true;
    // Waiting for its proof or its fix wave: their end pokes the plan stage again.
    if (!(await isPlanLanded(store.plan))) return false;
  }
  await removePlanCheckouts(planNameOf(plan.plan));
  return false;
}

async function finishStore({ plan }: PlanState, fold: WaveFold, callTool: FactoryToolCall): Promise<PlanLanding> {
  return (await callTool({ action: "plans.finish", plan }, "supervisor", { origin: fold.origin ?? undefined })).result as PlanLanding;
}

const landingFailureText = ({ plan, repo }: PlanState, error: unknown): string =>
  `plan ${planNameOf(plan)}: plans.finish of ${plan} (repository ${repo}) did not land, the stores after it wait: ${errorText(error)}`;

/**
 * Has `plans.finish` finish the interrupted landing of `store`, if it has one; false when that failed. The due plans'
 * sweep tries again every few minutes, so the same failure is noted once.
 */
async function finishInterruptedLanding(store: string, fold: WaveFold, callTool: FactoryToolCall): Promise<boolean> {
  const state = await readPlanState(store);
  if (state === null || (await unfinishedLanding(state)) === null) return true;
  try {
    await finishStore(state, fold, callTool);
    return true;
  } catch (error) {
    const text = landingFailureText(state, error);
    const { events } = await readWave(fold.id);
    const isNoted = events.some((event) => event.kind === "note" && event.text === text);
    if (!isNoted) await noteToSupervisor(fold.id, text, null, "plan_failed");
    return false;
  }
}

/** The wave's plan as one document (`plans.get`'s full card text); null for a store without a plan record. */
export async function wavePlanDocument(fold: WaveFold, callTool: FactoryToolCall): Promise<string | null> {
  try {
    const { card } = await callTool({ action: "plans.get", plan: fold.plan, full: true }, "supervisor", { origin: fold.origin ?? undefined });
    return card.text as string;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}
