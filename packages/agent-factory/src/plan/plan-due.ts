/**
 * The due plans of a brainstorm (contract plan-starts): starts every approved plan nothing holds back any more, and
 * tells the owner once which plans stay behind a cancelled or stuck one, or were refused their start.
 * - Run after a landing (`plan-landing.ts`), at the end of the wave runner's plan stage (`plan-stage.ts`), both through
 *   `pokeDuePlans`, and by `plans.start` without `plan` (the backend's sweep). Repeated and simultaneous runs are
 *   harmless: `startApprovedPlan` is idempotent and the notes are checked and written under one lock
 * - Also wakes the last ended wave of a plan whose landing was interrupted after the target moved: its plan stage
 *   finishes that landing, which nothing else would call. Not in a sandbox, which resumes nothing
 * - What is due is read from the plans' standing (`plan-standing.ts`), in the current release (`startInRelease`)
 * - A plan whose architect ended failed is not due: a repeated turn would cost money without end
 * - A waiting plan has no wave to note on: the note goes to a wave of the plan it waits for, and is left out without one
 */
import { basename, join } from "node:path";
import type { Item } from "memory-store";
import { card } from "../base/card.ts";
import { lockHeld, withLock } from "../base/lock.ts";
import { startInRelease } from "../base/release-call.ts";
import { isSandboxCall } from "../base/run.ts";
import { appendToolFailure } from "../base/run-facts.ts";
import { currentFactoryRoot, factoryHome } from "../base/settings.ts";
import { errorText } from "../base/util.ts";
import type { RunnerEnv } from "../task/launch.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { listWaves, liveWaveRunners, noteToSupervisor, pokeWave } from "../wave/wave-store.ts";
import { readArchitectLog } from "./architect.ts";
import { findBrainstorm, lookBrainstorm, sessionsOf } from "./brainstorm.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { planLinksOf } from "./plan-links.ts";
import { planStandings, planStoreWaves, type PlanStanding } from "./plan-standing.ts";
import { readPlanState } from "./plan-state.ts";
import { landingLockPath, lastEndedWave, unfinishedLanding } from "./plan-store.ts";

/** The plans that were due, by `plan_name`: the tags of the waves each start declared, or why it failed. */
export type DuePlans = { due: { plan: string; declared: string[]; error: string | null }[] };
type DueContext = { env?: RunnerEnv };
type JudgedPlan = { record: Item; standing: PlanStanding };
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
async function recordFailure(action: string, error: unknown): Promise<void> {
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
  if (!isSandboxCall()) {
    for (const plan of look.logs.plan.items) {
      await wakeInterruptedLanding(plan, wavesOfStore, env).catch((error: unknown) => recordFailure("wake an interrupted landing", error));
    }
  }
  const standings = await planStandings(brainstorm, look, wavesOfStore);
  const plans = new Map(look.logs.plan.items.map((record) => [record.id, { record, standing: standings.get(record.id)! }]));

  const due: DuePlans["due"] = [];
  const notes: OwnerNote[] = [];
  for (const plan of plans.values()) {
    if (!(await isDue(plan, wavesOfStore))) {
      notes.push(...(await heldBackNotes(plan, plans)));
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

/** Pokes the plan's last ended wave when a landing of one of its stores was interrupted. */
async function wakeInterruptedLanding(plan: Item, wavesOfStore: ReadonlyMap<string, WaveFile[]>, env: RunnerEnv | undefined): Promise<void> {
  const areInterrupted = await Promise.all(storesOf(plan).map(isLandingInterrupted));
  if (!areInterrupted.includes(true)) return;
  const wave = lastEndedWave(storesOf(plan).flatMap((store) => wavesOfStore.get(store)!));
  if (wave === undefined) return;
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

/** Whether the plan starts now: it is `ready`, or its start was cut off before it made a wave or an architect turn. */
async function isDue({ record, standing }: JudgedPlan, wavesOfStore: ReadonlyMap<string, WaveFile[]>): Promise<boolean> {
  if (standing.state === "ready") return true;
  // A landed plan may have no waves either, so having none is a cut-off start only while the plan runs.
  if (standing.state !== "running" || record.approved !== "yes") return false;
  const stores = storesOf(record);
  if (stores.some((store) => wavesOfStore.get(store)!.length > 0)) return false;
  const architectLogs = await Promise.all(stores.map(readArchitectLog));
  return !architectLogs.flat().some((event) => event.kind === "turn");
}

/** The notes on a plan that does not start: one per cancelled or stuck plan it waits for, or one on its refused start. */
async function heldBackNotes(plan: JudgedPlan, plans: ReadonlyMap<string, JudgedPlan>): Promise<OwnerNote[]> {
  const { state, after, isStarted, why } = plan.standing;
  if (isStarted || state !== "stuck") return [];
  const unfulfilled = after.filter((link) => !link.fulfilled).map((link) => plans.get(link.id)!);
  const blockers = unfulfilled.filter(({ standing }) => standing.state === "cancelled" || standing.state === "stuck");
  if (blockers.length > 0) return blockers.map((blocker) => blockedNote(plan, blocker));
  // Behind a deleted plan it is not due, whatever its other links say.
  const isStartRefused = after.length === planLinksOf(plan.record).length;
  return isStartRefused ? refusedStartNotes(plan, plans, why!) : [];
}

function blockedNote({ record }: JudgedPlan, blocker: JudgedPlan): OwnerNote {
  const { state, why } = blocker.standing;
  const reason = why === null ? state : `${state}: ${why}`;
  return {
    dependency: blocker.record,
    headline: `${labelOf(record)} stays behind ${labelOf(blocker.record)}`,
    detail: `${blocker.record.id} is ${reason}. ${record.id} starts by itself once ${blocker.record.id} landed; to start it without, change its links.`,
  };
}

/** The note on a refused start, on the plan's dependency that landed last; none for a plan without one. */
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
