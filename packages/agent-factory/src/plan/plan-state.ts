/**
 * A plan store's own log and its kept fold (contract `plan-state`): whether a plan was declared, landed, failed to land
 * and which minors waves it declared. Files in `<memoryStoreRoot()>/<store>/run/`:
 * - `plan.jsonl`: a memory-store `Log`, one `event` action per `PlanEvent`
 * - `plan.fold`: the Log's kept fold of the whole log, written under its own lock (`plan.lock`) and rebuilt by
 *   memory-store when missing or stale, so a log written before the fold existed reads the same state
 * - `landing.json`: the `LandingIntent` of a landing whose target may have moved, until its last step is done. A file of
 *   its own: the fold of an older release has no case for another event kind and would lose the plan
 */
import { mkdir, readFile, rm, stat } from "node:fs/promises";
import { join } from "node:path";
import { Log, record, type Fold } from "memory-store";
import { memoryStoreRoot } from "../base/store.ts";
import { ifMissing, writeAtomic } from "../base/util.ts";
import type { PlanState } from "../answers.ts";

export type PlanEvent = { at: string } & (
  | { kind: "declared"; repo: string; planName: string; branch: string; worktree: string; target: string; brainstormRepo: string; origin: string | null }
  | { kind: "landed"; target: string; commit: string; wavesReadAt?: string; foundOnTarget?: boolean }
  | { kind: "landing_failed"; reason: string }
  | { kind: "minors_declared"; wave: string }
);

/** A plan event as its writer gives it: `at` is stamped at the append. */
export type NewPlanEvent = PlanEvent extends infer Event ? (Event extends PlanEvent ? Omit<Event, "at"> : never) : never;

const PLAN_RECORD = record("plan", { describe: "A plan's declaration and the events its state folds from", fields: {} });

export const runDir = (store: string) => join(memoryStoreRoot(), store, "run");
const logPath = (store: string) => join(runDir(store), "plan.jsonl");
const landingIntentPath = (store: string) => join(runDir(store), "landing.json");

function applyEvent(store: string, state: PlanState | null, event: PlanEvent): PlanState {
  if (event.kind === "declared") {
    const { kind: _kind, at: _at, ...declared } = event;
    return { plan: store, ...declared, stage: "open", landed: null, landingFailure: null, minorsWaves: [] };
  }
  if (state === null) throw new Error(`plan ${store}: its log starts with ${event.kind}, not declared`);
  switch (event.kind) {
    case "landed": {
      const { kind: _kind, ...landed } = event;
      return { ...state, stage: "landed", landed, landingFailure: null };
    }
    case "landing_failed":
      return { ...state, stage: "landing_failed", landingFailure: { reason: event.reason, at: event.at } };
    case "minors_declared":
      return { ...state, minorsWaves: [...state.minorsWaves, event.wave] };
  }
}

/** The plan's fold; the store is part of the state (`plan`) and of its errors. */
function planFold(store: string): Fold<PlanState | null> {
  return {
    // A new version whenever `applyEvent` or `PlanState` changes: memory-store then replays each plan once.
    version: "3",
    initial: null,
    // SAFETY: every action of a plan log is a plan event appendPlanEvent wrote.
    step: (state, action) => applyEvent(store, state, action.data as unknown as PlanEvent),
  };
}

const planLog = (store: string) => new Log(PLAN_RECORD, logPath(store), {}, { fold: planFold(store) });

/** The kept fold of `store`; null when the store is no plan. */
export async function readPlanState(store: string): Promise<PlanState | null> {
  // Checked first: `folded()` takes the log's lock, which would write a file into a store that is no plan.
  if ((await ifMissing(stat(logPath(store)), null)) === null) return null;
  return (await planLog(store).folded()).state;
}

/**
 * Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
 * current state (a compare-and-append): null appends nothing. Answers the state after it.
 */
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null> {
  await mkdir(runDir(store), { recursive: true });
  let state: PlanState | null = null;
  await planLog(store).appendWith(async (view) => {
    state = view.fold as PlanState | null;
    const chosen = typeof event === "function" ? await event(state) : event;
    if (chosen === null) return null;
    const written = { ...chosen, at: new Date().toISOString() } as PlanEvent;
    state = applyEvent(store, state, written);
    return [{ op: "event", data: { ...written } }];
  }, "factory");
  return state;
}

/** Whether the plan's last landing covers a wave declared at `declaredAt`: it waits for all of the plan's waves to be final, so it covers each declared until it read them. */
export function lastLandingCovers({ landed }: Pick<PlanState, "landed">, declaredAt: string): boolean {
  return landed !== null && declaredAt <= (landed.wavesReadAt ?? landed.at);
}

/** What finishing a landing needs once the target moved, for a call after the landing's process died. */
export interface LandingIntent {
  /** The commit the target moves to. */
  commit: string;
  wavesReadAt: string;
  /** The ids of the waves the landing covers first. */
  newlyCovered: string[];
  /**
   * The goal commits below `commit`, oldest first, each with the ids of the waves whose change it holds: the goal's own
   * first, then those without a goal. Absent in an intent of an earlier release.
   */
  goalCommits?: { commit: string; waves: string[] }[];
  /** Why the module map or changelog was not rendered into the commit. */
  renderError: string | null;
  /** The owner notes file's `fileStamp` right before the landing appended to it; absent until then. */
  ownerNotesStamp?: string | null;
}

export async function writeLandingIntent(store: string, intent: LandingIntent): Promise<void> {
  await writeAtomic(landingIntentPath(store), JSON.stringify(intent));
}

export async function readLandingIntent(store: string): Promise<LandingIntent | null> {
  const text = await ifMissing(readFile(landingIntentPath(store), "utf8"), null);
  return text === null ? null : (JSON.parse(text) as LandingIntent);
}

export async function clearLandingIntent(store: string): Promise<void> {
  await rm(landingIntentPath(store), { force: true });
}
