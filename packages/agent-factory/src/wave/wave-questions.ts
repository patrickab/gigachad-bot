/**
 * The orchestrator's own questions in its wave's log, the one home of whether one is open and of the message ids its
 * turns were given. A question is a `note` by the orchestrator without a task.
 * - With a `message` id it is open while no `answered` names the id, wherever in the log: the answer may come first
 * - Without one (the factory's own, or asked before pools) a later `message` or `answered` `null` closes it
 * - Only an open question without a `default` rests the wave; one with a default is still open
 * - An answer to one without an id wakes the orchestrator through its `answered` event (`untoldAnswerCount`): the message
 *   itself looks like any plain one
 * - The recording functions append under the log's lock, once per id. The text of an answer stays in the pool
 * - No answer is recorded while a runner of an older release drives the wave: it dies of an `answered` event
 *   (`older-messages.ts` closes the question there)
 */
import type { PoolMessage } from "harness-bridge/message-pools";
import { isWaking, parsePool } from "../agents/messages.ts";
import type { DecisionAsk } from "../answers.ts";
import { hasOlderWaveRunner } from "../base/release-roots.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { givenTaskCount, type WaveEvent, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, pokeWave, readWave } from "./wave-store.ts";

/** `id`: of its pool message, null for one without. `default`: what the orchestrator takes unanswered, null: it waits. */
export type OrchestratorQuestion = { id: string | null; text: string; default: string | null; ask?: DecisionAsk };

type QuestionNote = Extract<WaveEvent, { kind: "note" }>;

export const isOwnQuestion = (event: WaveEvent): event is QuestionNote => event.kind === "note" && event.by === "orchestrator" && event.taskId === null;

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

/** The newest open own question without an id. */
export function openQuestionWithoutId(events: readonly WaveEvent[]): QuestionNote | undefined {
  return events.findLast((event, index): event is QuestionNote => isOpenQuestionAt(events, index) && (event as QuestionNote).message === undefined);
}

/** Whether an open own question has no default: nothing goes on until it is answered. */
export function hasRestingQuestion(events: readonly WaveEvent[]): boolean {
  return events.some((event, index) => isOpenQuestionAt(events, index) && ((event as QuestionNote).default ?? null) === null);
}

/** Whether an own question asked at or after `at` is open. */
export function hasOpenQuestionSince(events: readonly WaveEvent[], at: string): boolean {
  return events.some((event, index) => event.at >= at && isOpenQuestionAt(events, index));
}

/**
 * How many answers to own questions without an id no settled turn was given. Counted, not judged by a later `told`: that
 * may be of a turn that began before the answer came.
 */
export function untoldAnswerCount(events: readonly WaveEvent[]): number {
  const answered = events.filter((event) => isAnswerTo(event, null)).length;
  const told = events.reduce((sum, event) => sum + (event.kind === "told" ? (event.answers ?? 0) : 0), 0);
  return answered - told;
}

/**
 * Whether the pool message `message` to the orchestrator starts a turn. What came back undelivered names only its id: the
 * log knows the questions of the orchestrator's own pool, one of another pool counts as a question.
 */
export function wakesOrchestrator(message: PoolMessage, events: readonly WaveEvent[]): boolean {
  const isOwnPool = parsePool(message.pool)?.kind === "orchestrator";
  return isWaking(message, (original) => !isOwnPool || events.some((event) => isOwnQuestion(event) && event.message === original));
}

/**
 * Whether an orchestrating wave given no task (the factory's conflict tasks do not count) waits on its orchestrator's
 * question: its runner takes no orchestrating turn and rests, and the wave is not interrupted.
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
 * - Records nothing while a runner of an older release drives the wave
 * - Records the orchestrator's `answer_wait` span (contract run-facts) from the question's event on
 * - Pokes a building or orchestrating wave so that its orchestrator's turn comes at once
 */
export async function recordOrchestratorAnswer(wave: string, question: string | null): Promise<void> {
  let asked: QuestionNote | undefined;
  let hasRunnerWork = false;
  const appended = await appendWaveEvents(wave, async (fold) => {
    const { events } = await readWave(wave);
    asked = question === null ? openQuestionWithoutId(events) : events.filter(isOwnQuestion).findLast((event) => event.message === question);
    const isNothingToClose = question === null ? asked === undefined : events.some((event) => isAnswerTo(event, question));
    if (isNothingToClose || (await hasOlderWaveRunner(wave))) return null;
    hasRunnerWork = fold.stage === "building" || fold.stage === "orchestrating";
    return [{ kind: "answered", question }];
  });
  if (appended === null) return;
  // Absent when the answer is recorded before its question.
  const startedAt = (asked as QuestionNote | undefined)?.at;
  if (startedAt !== undefined) await recordAnswerWait(wave, startedAt);
  if (hasRunnerWork) await pokeWave(wave);
}

/** The orchestrator's wait, from its question at `startedAt` until now, as a span of its run facts. */
export async function recordAnswerWait(wave: string, startedAt: string): Promise<void> {
  await recordRunFact({ fact: "span", wave, kind: "answer_wait", agent: `orchestrator:${wave}`, startedAt, endedAt: new Date().toISOString() });
}

/** Ids of the pool messages a settled turn was given. */
export function toldMessageIds(events: readonly WaveEvent[]): Set<string> {
  return new Set(events.flatMap((event) => (event.kind === "told" ? (event.messages ?? []) : [])));
}
