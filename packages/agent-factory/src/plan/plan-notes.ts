/**
 * The notes on a plan that its supervisor is told once, though the due plans' sweep and repeated landings meet the same
 * state again, and the one check whether a note was told. That is read from the wave logs, which hold the notes.
 * - A note is recognised by who wrote it and how its text begins: rewording that beginning tells every running plan once more
 */
import type { FactoryCard } from "../base/card.ts";
import { errorText, FactoryError, oneLine } from "../base/util.ts";
import type { PlanState } from "../answers.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { noteToSupervisor, planNameOf } from "../wave/wave-store.ts";
import { lastEndedWave } from "./plan-store.ts";

/** What identifies a note: its writer and the beginning of its text. */
export type NoteIdentity = { by: "plan" | "plan_failed"; beginning: string };

/** Whether one of `waves` carries the note, written at `since` or later. */
export function isNoted(waves: readonly WaveFile[], { by, beginning }: NoteIdentity, since = ""): boolean {
  return waves.some(({ events }) => events.some((event) => event.kind === "note" && event.by === by && event.at >= since && event.text.startsWith(beginning)));
}

/**
 * Tells the supervisor `beginning` followed by `rest` on the most recently ended of `waves`, as a failure of the plan,
 * unless one of them carries a note with that beginning; nothing without a wave.
 */
export async function noteFailureOnce(waves: WaveFile[], beginning: string, rest = "", card?: FactoryCard): Promise<void> {
  const wave = lastEndedWave(waves);
  if (wave === undefined || isNoted(waves, { by: "plan_failed", beginning })) return;
  await noteToSupervisor(wave.declaration.id, `${beginning}${rest}`, null, "plan_failed", card);
}

const landingFailureBeginning = (planName: string) => `plan ${planName}: plans.finish of `;

/** The note of a store's failed landing; the message of an error that is not the factory's own, e.g. git's, on one line. */
export function landingFailureText({ plan, repo }: PlanState, error: unknown): string {
  const reason = error instanceof FactoryError ? error.message : oneLine(errorText(error));
  return `${landingFailureBeginning(planNameOf(plan))}${plan} (repository ${repo}) did not land, the stores after it wait: ${reason}`;
}

/** What a landing refused for want of the plan's commit message says, to its caller and once to the supervisor. */
export function missingMessageText(planName: string, planId: string): string {
  return `plan ${planName} has no commit message to land with: its supervisor writes commit_title and commit_body of ${planId} with brainstorm.call (record plan, op edit). The plan lands by itself after that`;
}

/** Whether one of the plan's `waves` carries a `landingFailureText` of any of its stores, written at `since` or later. */
export function isLandingFailureNoted(planName: string, waves: readonly WaveFile[], since: string): boolean {
  return isNoted(waves, { by: "plan_failed", beginning: landingFailureBeginning(planName) }, since);
}
