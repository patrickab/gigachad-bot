/**
 * The due plans of a brainstorm: starts every approved plan that has not started, completes the starts that were cut off
 * or have a goal whose wave may be declared since, and tells the owner once which plans were refused their start.
 * - Run after a landing (`plan-landing.ts`), at the end of the wave runner's plan stage (`plan-stage.ts`) and after a
 *   change of links (`link-changes.ts`), all through `pokeDuePlans`, and by `plans.start` without `plan` (the backend's sweep). Repeated and simultaneous runs are
 *   harmless: `startApprovedPlan` is idempotent and the notes are checked and written under one lock
 * - Also wakes each queued wave whose goals are in its plan and whose links hold its start back no more: a runner of an earlier release does not poke the
 *   waves behind its own unless their records name it
 * - Also wakes the last ended wave of a plan whose landing died, after the target moved or before (it waited for its proof
 *   or for the target's checkout): its plan stage goes on with that landing, which nothing else would call
 * - Starts an architect again whose turn died with its process, until `MAX_CUT_OFF_TURNS` in a row did (`architect.ts`):
 *   that of a store without waves, once no wave of the plan is open (an open wave's end runs the approval)
 * - A sandbox resumes and wakes none of these
 * - What is due is read from the plans' standing (`plan-standing.ts`), in the current release (`startInRelease`)
 * - A plan whose architect ended failed is not due: a repeated turn would cost money without end. Nor is a finished plan
 *   whose landing failed since its last wave ended woken
 * - A plan refused its start has no wave to note on: the note goes to a wave of a plan its goals link to, and is left out
 *   without one
 */
import { basename, join } from "node:path";
import type { Item } from "memory-store";
import { card } from "../base/card.ts";
import { lockHeld, withLock } from "../base/lock.ts";
import { startInRelease } from "../base/release-call.ts";
import { isSandboxCall } from "../base/run.ts";
import { appendToolFailure } from "../base/run-facts.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { factoryHome } from "../base/home.ts";
import { readJob } from "../base/job.ts";
import { errorText } from "../base/util.ts";
import { proofKind, proofView } from "../central-worktree/central.ts";
import type { BrainstormLook, PlanState } from "../answers.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { upstreamsHolding } from "../wave-graph/upstreams.ts";
import { waveUpstreams } from "../wave/wave-links.ts";
import { goalsGoneFromPlan } from "../wave/wave-queue.ts";
import { waveFinal, type FoldedWave } from "../wave/wave-record.ts";
import { listWaves, liveWaveRunners, noteToSupervisor, pokeWave } from "../wave/wave-store.ts";
import { architectJob, cutOffTurns } from "./architect.ts";
import { findBrainstorm, lookBrainstorm, sessionsOf, type Brainstorm } from "./brainstorm.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { hasDeclarableGoal, planStandings, planStoreWaves, standingLandingFailure, type PlanStanding } from "./plan-standing.ts";
import { readPlanState } from "./plan-state.ts";
import { landingLockPath, lastEndedWave, unfinishedLanding } from "./plan-store.ts";

/** The plans that were due, by `plan_name`: the tags of the waves each start declared, or why it failed. */
export type DuePlans = { due: { plan: string; declared: string[]; error: string | null }[] };
type DueContext = { env?: RunnerEnv };
type JudgedPlan = { record: Item; standing: PlanStanding; specificationIds: string[] };
/** `headline` identifies the note: it is written once, whatever `detail` says later. `dependency`: the plan whose wave carries it. */
type OwnerNote = { dependency: Item; headline: string; detail: string };

const storesOf = (plan: Item) => plan.factory_plans as string[];
const labelOf = (plan: Item) => `${plan.id} (${plan.plan_name})`;

/** Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a brainstorm. */
export async function startDuePlans(brainstormRepo: string, context: DueContext): Promise<DuePlans> {
  return startInRelease(await currentFactoryRoot(), "plans.start", { repo: brainstormRepo }, context, () => startDuePlansHere(brainstormRepo, context));
}

/** `startDuePlans` for a caller whose own work is done: a failure is recorded as a tool failure of the factory, never thrown. */
export async function pokeDuePlans(brainstormRepo: string, context: DueContext): Promise<void> {
  try {
    await startDuePlans(brainstormRepo, context);
  } catch (error) {
    await recordFailure("start due plans", error);
  }
}

/** Records a failure nobody waits for as a tool failure of the factory. */
export async function recordFailure(action: string, error: unknown): Promise<void> {
  await appendToolFailure(null, { tool: "plans", action, error: errorText(error), agent: "" }, "factory").catch((logError: unknown) => {
    console.error(`factory: recording a failure to ${action} failed`, error, logError);
  });
}

/** `startDuePlans` in this process's release. */
async function startDuePlansHere(brainstormRepo: string, { env }: DueContext): Promise<DuePlans> {
  const brainstorm = findBrainstorm(brainstormRepo);
  if (brainstorm === null) return { due: [] };
  const look = await lookBrainstorm(brainstorm);
  const wavesOfStore = await planStoreWaves(look);
  const standings = await planStandings(brainstorm, look, wavesOfStore);
  const judged = (record: Item): JudgedPlan => {
    const specifications = look.logs.specification.items.filter((item) => item.plan_name === record.plan_name);
    return { record, standing: standings.get(record.id)!, specificationIds: specifications.map((item) => item.id) };
  };
  const plans = new Map(look.logs.plan.items.map((record) => [record.id, judged(record)]));
  if (!isSandboxCall()) {
    for (const plan of plans.values()) {
      await wakeInterruptedLanding(plan, wavesOfStore, env).catch((error: unknown) => recordFailure("wake an interrupted landing", error));
    }
    await wakeFreedWaves([...wavesOfStore.values()].flat(), env);
  }

  const due: DuePlans["due"] = [];
  const notes: OwnerNote[] = [];
  for (const plan of plans.values()) {
    if (!(await isDue(brainstorm, look, plan, wavesOfStore))) {
      const { state, isStarted, why } = plan.standing;
      const isStartRefused = !isStarted && state === "stuck";
      if (isStartRefused) notes.push(...(await refusedStartNotes(plan, plans, why!)));
      continue;
    }
    const planName = String(plan.record.plan_name);
    try {
      const { declared } = await startApprovedPlan(brainstormRepo, planName, { origin: sessionsOf(plan.record)[0], env });
      due.push({ plan: planName, declared, error: null });
    } catch (error) {
      due.push({ plan: planName, declared: [], error: errorText(error) });
      notes.push(...(await refusedStartNotes(plan, plans, errorText(error))));
    }
  }
  if (notes.length > 0) await noteOnce(brainstormRepo, notes);
  return { due };
}

/** Pokes the queued ones of `waves` that can start: links hold them no more, goals are in the plan. One that fails keeps no other asleep. */
async function wakeFreedWaves(waves: readonly FoldedWave[], env: RunnerEnv | undefined): Promise<void> {
  for (const { fold } of waves.filter((wave) => wave.fold.stage === "queued")) {
    try {
      const isHeld = upstreamsHolding("start", await waveUpstreams(fold)).length > 0;
      if (!isHeld && (await goalsGoneFromPlan(fold)).length === 0) await pokeWave(fold.id, env);
    } catch (error) {
      await recordFailure("wake a queued wave", error);
    }
  }
}

/** Pokes the plan's last ended wave when a landing of one of its stores was interrupted or the finished plan was left unlanded. */
async function wakeInterruptedLanding(plan: JudgedPlan, wavesOfStore: ReadonlyMap<string, FoldedWave[]>, env: RunnerEnv | undefined): Promise<void> {
  const stores = storesOf(plan.record);
  const waves = stores.flatMap((store) => wavesOfStore.get(store)!);
  const wave = lastEndedWave(waves);
  if (wave === undefined) return;
  const isInterrupted = (await Promise.all(stores.map(isLandingInterrupted))).includes(true);
  if (!isInterrupted && !(await isLeftUnlanded(plan, waves))) return;
  // A live runner is at the plan stage itself, and may be the caller: poking it after a failure would repeat it at once.
  const isAwake = (await liveWaveRunners(wave.declaration.id)).length > 0;
  if (!isAwake) await pokeWave(wave.declaration.id, env);
}

/** Whether the store's landing stopped after the target moved; false while its process runs. */
async function isLandingInterrupted(store: string): Promise<boolean> {
  const state = await readPlanState(store);
  if (state === null || (await unfinishedLanding(state)) === null) return false;
  return !(await lockHeld(landingLockPath(store)));
}

/** Whether the plan could land, its landing did not fail since its last wave ended, and no process works on it. */
async function isLeftUnlanded(plan: JudgedPlan, waves: FoldedWave[]): Promise<boolean> {
  if (plan.standing.state !== "running" || !isFinished(plan, waves)) return false;
  const stores = storesOf(plan.record);
  const states = (await Promise.all(stores.map(readPlanState))).filter((state) => state !== null);
  const hasFailed = standingLandingFailure(states, waves) !== undefined || (await isLandingFailureNoted(plan, waves));
  if (hasFailed) return false;
  const areLanding = await Promise.all(stores.map((store) => lockHeld(landingLockPath(store))));
  const runners = await Promise.all(waves.map((wave) => liveWaveRunners(wave.declaration.id)));
  const isWorkedOn = areLanding.includes(true) || runners.flat().length > 0;
  return !isWorkedOn && !(await isBeingProven(states));
}

/** Whether every wave of the plan is final and every specification has a merged one. */
function isFinished({ specificationIds }: JudgedPlan, waves: FoldedWave[]): boolean {
  const mergedWaves = waves.filter((wave) => wave.fold.stage === "merged");
  const mergedIds = new Set(mergedWaves.flatMap((wave) => wave.fold.specifications ?? []));
  const isEveryWaveFinal = waves.every((wave) => waveFinal(wave.fold.stage));
  return isEveryWaveFinal && mergedWaves.length > 0 && specificationIds.every((id) => mergedIds.has(id));
}

/**
 * Whether the plan stage noted a failed landing (`landingFailureText` in `plan-stage.ts`) since the last wave ended.
 * Not every failure is recorded in the plan's log: waking the plan for such a one would repeat its note on every sweep.
 */
async function isLandingFailureNoted({ record }: JudgedPlan, waves: FoldedWave[]): Promise<boolean> {
  const lastEndedAt = lastEndedWave(waves)?.fold.spent.since ?? "";
  const failure = `plan ${record.plan_name}: plans.finish of `;
  const wavesWithEvents = await listWaves({ ids: waves.map((wave) => wave.declaration.id) });
  return wavesWithEvents.some((wave) => wave.events.some((event) => event.kind === "note" && event.at >= lastEndedAt && event.text.startsWith(failure)));
}

/** Whether a gate proof of one of the plans' central branches runs: its runner wakes the plan when it ends. */
async function isBeingProven(plans: readonly PlanState[]): Promise<boolean> {
  // A proof whose record does not read is none that runs.
  const proofs = await Promise.all((await proofKind.ids()).map((id) => proofView(id).catch(() => undefined)));
  return proofs.some((proof) => proof?.running && plans.some(({ repo, branch }) => proof.repo === repo && proof.branch === branch));
}

/**
 * Whether the plan's start is to run now: it is `ready`; or a goal without a wave may get one, its upstreams in other
 * repositories having merged or its declaration having been cut off; or the start was cut off before its first architect
 * turn, leaving no wave, or within the turn of a store without waves, no wave of the plan being open. An architect that
 * failed, or was cut off too often, makes such a plan `stuck`.
 */
async function isDue(brainstorm: Brainstorm, look: BrainstormLook, { record, standing }: JudgedPlan, wavesOfStore: ReadonlyMap<string, FoldedWave[]>): Promise<boolean> {
  if (standing.state === "ready") return true;
  // A landed plan may have no waves either, so having none is a cut-off start only while the plan runs.
  if (standing.state !== "running" || record.approved !== "yes") return false;
  if (await hasDeclarableGoal(brainstorm, look, record, wavesOfStore)) return true;
  const stores = storesOf(record);
  const waves = stores.flatMap((store) => wavesOfStore.get(store)!);
  if (waves.some((wave) => !waveFinal(wave.fold.stage))) return false;
  const architects = await Promise.all(stores.map(async (store) => ({ store, ...(await readJob(architectJob, store)) })));
  const hasTurn = architects.some(({ record: events }) => events.some((event) => event.kind === "turn"));
  const isBeforeFirstTurn = waves.length === 0 && !hasTurn;
  if (isBeforeFirstTurn) return true;
  // While another store's architect works, the standing hides one that failed: the start would repeat it.
  const isArchitectAtWork = architects.some(({ state }) => state === "running");
  const isStoreCutOff = architects.some((architect) => wavesOfStore.get(architect.store)!.length === 0 && cutOffTurns(architect) > 0);
  return !isSandboxCall() && !isArchitectAtWork && isStoreCutOff;
}

/** The note on a refused start, on the plan among those its goals link to that landed last; none for a plan without one. */
async function refusedStartNotes({ record, standing }: JudgedPlan, plans: ReadonlyMap<string, JudgedPlan>, refusal: string): Promise<OwnerNote[]> {
  const dependencies = standing.after.map((link) => plans.get(link.id)!.record);
  const landings = await Promise.all(dependencies.map(async (dependency) => ({ dependency, at: await landedAt(dependency) })));
  const lastLanding = landings.toSorted((first, second) => first.at.localeCompare(second.at)).at(-1);
  if (lastLanding === undefined) return [];
  return [
    {
      dependency: lastLanding.dependency,
      headline: `${labelOf(record)} is due, but its start is refused`,
      detail: `${refusal}. It starts by itself once nothing refuses it.`,
    },
  ];
}

/** When the last store of the plan landed; "" without a landing. */
async function landedAt(plan: Item): Promise<string> {
  const states = await Promise.all(storesOf(plan).map(readPlanState));
  return states.map((state) => state?.landed?.at ?? "").toSorted().at(-1) ?? "";
}

/** Writes each note on its dependency's most recently ended wave, unless a wave of that plan already carries it. */
async function noteOnce(brainstormRepo: string, notes: OwnerNote[]): Promise<void> {
  const lock = join(factoryHome(), "locks", `due-plan-notes-${basename(brainstormRepo)}`);
  await withLock(lock, `the waiting plans of ${brainstormRepo} are being noted`, Infinity, async () => {
    for (const { dependency, headline, detail } of notes) {
      // Read under the lock: another run may have written the note since.
      const waves = (await Promise.all(storesOf(dependency).map((store) => listWaves({ plan: store })))).flat();
      const lastEnded = lastEndedWave(waves);
      const isNoted = waves.some((wave) => wave.events.some((event) => event.kind === "note" && event.by === "plan_failed" && event.text.startsWith(headline)));
      if (lastEnded === undefined || isNoted) continue;
      await noteToSupervisor(lastEnded.declaration.id, `${headline}: ${detail}`, null, "plan_failed", card("plan", "attention", headline, { text: detail }));
    }
  });
}
