/**
 * The orchestrator's own questions in its wave's log, the one home of whether one is open and of the message ids its
 * turns were given. A question is a `note` by the orchestrator without a task.
 * - With a `message` id it is open while no `answered` names the id, wherever in the log: the answer may come first
 * - Without one (the factory's own, or asked before pools) a later `message` or `answered` `null` closes it
 * - Only an open question without a `default` rests the wave; one with a default is still open
 * - The recording functions append under the log's lock, once per id. The text of an answer stays in the pool
 */
import type { DecisionAsk } from "../answers.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { givenTaskCount, type WaveEvent, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, pokeWave, readWave } from "./wave-store.ts";

/** `id`: of its pool message, null for one without. `default`: what the orchestrator takes unanswered, null: it waits. */
export type OrchestratorQuestion = { id: string | null; text: string; default: string | null; ask?: DecisionAsk };

type QuestionNote = Extract<WaveEvent, { kind: "note" }>;

const isOwnQuestion = (event: WaveEvent): event is QuestionNote => event.kind === "note" && event.by === "orchestrator" && event.taskId === null;

const isAnswerTo = (event: WaveEvent, question: string | null): boolean => event.kind === "answered" && event.question === question;

/** Whether the own question at `index` of `events` is open. */
export function isOrchestratorQuestionOpenAt(events: readonly WaveEvent[], index: number): boolean {
  const { message } = events[index] as QuestionNote;
  if (message !== undefined) return !events.some((event) => isAnswerTo(event, message));
  return !events.slice(index + 1).some((event) => event.kind === "message" || isAnswerTo(event, null));
}

const isOpenQuestionAt = (events: readonly WaveEvent[], index: number): boolean => isOwnQuestion(events[index]) && isOrchestratorQuestionOpenAt(events, index);

/** The index of the newest open own question; -1 when none. */
export function openOrchestratorQuestionIndex(events: readonly WaveEvent[]): number {
  return events.findLastIndex((_, index) => isOpenQuestionAt(events, index));
}

/** The newest open own question; null: none. */
export function openOrchestratorQuestion(events: readonly WaveEvent[]): OrchestratorQuestion | null {
  const index = openOrchestratorQuestionIndex(events);
  if (index === -1) return null;
  const { message, text, default: fallback, ask } = events[index] as QuestionNote;
  return { id: message ?? null, text, default: fallback ?? null, ...(ask === undefined ? {} : { ask }) };
}

/** Whether an open own question has no default: nothing goes on until it is answered. */
export function hasRestingQuestion(events: readonly WaveEvent[]): boolean {
  return events.some((event, index) => isOpenQuestionAt(events, index) && ((event as QuestionNote).default ?? null) === null);
}

/**
 * Whether an orchestrating wave given no task (the factory's conflict tasks do not count) waits on its orchestrator's
 * question: its runner takes no turn and rests, and the wave is not interrupted.
 */
export function awaitsOrchestratorAnswer(fold: Pick<WaveFold, "stage" | "tasks" | "fixes" | "conflicts" | "minorsTasks">, events: readonly WaveEvent[]): boolean {
  return fold.stage === "orchestrating" && givenTaskCount(fold) === 0 && hasRestingQuestion(events);
}

export async function recordOrchestratorQuestion(wave: string, question: OrchestratorQuestion & { id: string }): Promise<void> {
  const { id, text, default: fallback, ask } = question;
  await appendWaveEvents(wave, async () => {
    const { events } = await readWave(wave);
    const isRecorded = events.some((event) => isOwnQuestion(event) && event.message === id);
    if (isRecorded) return null;
    return [{ kind: "note", by: "orchestrator", taskId: null, text, message: id, default: fallback, ...(ask === undefined ? {} : { ask }) }];
  });
}

/**
 * Answered or returned. null: the open question without an id.
 * - Records the orchestrator's `answer_wait` span (contract run-facts) from the question's event on
 * - Pokes a building or orchestrating wave so that its orchestrator's turn comes at once
 */
export async function recordOrchestratorAnswer(wave: string, question: string | null): Promise<void> {
  let asked: QuestionNote | undefined;
  let hasRunnerWork = false;
  const appended = await appendWaveEvents(wave, async (fold) => {
    const { events } = await readWave(wave);
    const index = events.findLastIndex(
      (event, position) => isOwnQuestion(event) && (question === null ? event.message === undefined && isOrchestratorQuestionOpenAt(events, position) : event.message === question),
    );
    const isNothingToClose = question === null ? index === -1 : events.some((event) => isAnswerTo(event, question));
    if (isNothingToClose) return null;
    asked = events[index] as QuestionNote | undefined;
    hasRunnerWork = fold.stage === "building" || fold.stage === "orchestrating";
    return [{ kind: "answered", question }];
  });
  if (appended === null) return;
  // Absent when the answer is recorded before its question.
  const startedAt = (asked as QuestionNote | undefined)?.at;
  if (startedAt !== undefined) await recordRunFact({ fact: "span", wave, kind: "answer_wait", agent: `orchestrator:${wave}`, startedAt, endedAt: new Date().toISOString() });
  if (hasRunnerWork) await pokeWave(wave);
}

/** Ids of the pool messages a settled turn was given. */
export function toldMessageIds(events: readonly WaveEvent[]): Set<string> {
  return new Set(events.flatMap((event) => (event.kind === "told" ? (event.messages ?? []) : [])));
}
