/**
 * The questions of an orchestrated wave: its orchestrator's own to the supervisor, and its coders' to the orchestrator.
 *
 * The orchestrator's own, in its wave's log: the one home of whether one is open and of the message ids its turns were
 * given. A question is a `note` by the orchestrator without a task.
 * - With a `message` id it is open while no `answered` names the id, wherever in the log: the answer may come first
 * - Without one (the factory's own, or asked before pools) a later `message` or `answered` `null` closes it
 * - Only an open question without a `default` rests the wave; one with a default is still open
 * - An answer to one without an id wakes the orchestrator through its `answered` event (`untoldAnswerCount`): the message
 *   itself looks like any plain one
 * - The recording functions append under the log's lock, once per id. The text of an answer stays in the pool
 * - No answer is recorded while a runner of an older release drives the wave: it dies of an `answered` event
 *   (`older-messages.ts` closes the question there)
 *
 * A coder's (contract coder-build, "The orchestrator"): a pool message that a turn answers with `reply`. The pools alone
 * know whether one is open; the task's session names the one its coder waits on.
 * - `postOlderQuestions` is the switch for a question asked before the pools, which has no message: delete it with
 *   `CoderQuestion.isInPools` once no task on any machine waits on a question without `questionMessage`
 */
import type { MessageId, PoolMessage } from "harness-bridge/message-pools";
import { openQuestions, postMessage } from "../agents/message-client.ts";
import { derivedMessageId, isWaking, parsePool, postAddress } from "../agents/messages.ts";
import type { DecisionAsk, TaskView } from "../answers.ts";
import { hasOlderWaveRunner } from "../base/release-roots.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { sessionSummary } from "../task/task-views.ts";
import { tasksWithIds } from "../task/tasks.ts";
import { waveCoderSeat } from "./coder-seat.ts";
import { givenTaskCount, passedOnNoteIndex, type WaveEvent, type WaveFold } from "./wave-record.ts";
import { appendWaveEvents, pokeWave } from "./wave-store.ts";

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

/** The newest open own question without an id. */
export function openQuestionWithoutId(events: readonly WaveEvent[]): QuestionNote | undefined {
  return events.findLast((event, index): event is QuestionNote => isOpenQuestionAt(events, index) && (event as QuestionNote).message === undefined);
}

/** Whether an open own question has no default: nothing goes on until it is answered. */
export function hasRestingQuestion(events: readonly WaveEvent[]): boolean {
  return events.some((event, index) => isOpenQuestionAt(events, index) && ((event as QuestionNote).default ?? null) === null);
}

/** Whether an own question asked at or after `at` is open. */
function hasOpenQuestionSince(events: readonly WaveEvent[], at: string): boolean {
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
  await appendWaveEvents(wave, async (_fold, readEvents) => {
    const events = await readEvents();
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
  const appended = await appendWaveEvents(wave, async (fold, readEvents) => {
    const events = await readEvents();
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

/** What the coder of a task at rest waits on. `askedAt`: when its task began to wait. */
export interface CoderQuestion {
  key: string;
  taskId: string;
  text: string;
  ask?: DecisionAsk;
  askedAt: string;
  /** Of its pool message; derived for one asked before the pools (`isInPools` false). */
  message: MessageId;
  isInPools: boolean;
}

/** The questions the wave's coders wait on, their runners gone; `views`: its started tasks by key. */
export async function awaitedCoderQuestions(views: ReadonlyMap<string, TaskView>): Promise<CoderQuestion[]> {
  const waiting = [...views].filter(([, task]) => task.state === "waiting_answer" && !task.running);
  const records = await tasksWithIds(waiting.map(([, task]) => task.id));
  const questions = await Promise.all(
    waiting.map(async ([key, { id }]) => {
      const record = records.get(id);
      if (record === undefined) return [];
      const { snapshot } = await sessionSummary({ dir: record.sessionDir, id: record.sessionId });
      const { state, question, ask, questionMessage, at: askedAt } = snapshot ?? {};
      const isWaiting = state === "waiting_answer" && question !== undefined && typeof askedAt === "string";
      if (!isWaiting) return [];
      const message = (questionMessage as MessageId | undefined) ?? derivedMessageId("coder-question", id, askedAt);
      return [{ key, taskId: id, text: question, ...(ask && { ask }), askedAt, message, isInPools: questionMessage !== undefined }];
    }),
  );
  return questions.flat();
}

/** Posts those of `questions` asked before the pools to the orchestrator, until a turn was given them; `events`: the wave's log. */
export async function postOlderQuestions(fold: WaveFold, questions: readonly CoderQuestion[], events: readonly WaveEvent[]): Promise<void> {
  const told = toldMessageIds(events);
  const unposted = questions.filter(({ message, isInPools }) => !isInPools && !told.has(message));
  for (const { key, text, ask, message } of unposted) {
    const { pool, post, partner } = waveCoderSeat(fold, key);
    await postMessage({ kind: "question", id: message, pool, from: post, to: partner, text, default: null, ...(ask && { data: { ask } }) });
  }
}

/**
 * Those of `questions` a turn was given and left to nobody: still open, not noted to the supervisor, and no question
 * the orchestrator asked since is open. `events`: the wave's log.
 */
export async function questionsLeftOpen(wave: string, questions: readonly CoderQuestion[], events: readonly WaveEvent[]): Promise<CoderQuestion[]> {
  const told = toldMessageIds(events);
  const unsettled = questions.filter(({ taskId, askedAt, message }) => told.has(message) && passedOnNoteIndex({ id: taskId, at: askedAt }, events) === -1);
  if (unsettled.length === 0) return [];

  const open = new Map((await openQuestions(postAddress({ role: "orchestrator", wave }))).map((question) => [question.id, question]));
  return unsettled.filter(({ message, askedAt }) => {
    const question = open.get(message);
    if (question === undefined) return false;
    // The coder's task rests some time after the question was stored, one asked before the pools was stored later.
    const since = question.at < askedAt ? question.at : askedAt;
    return !hasOpenQuestionSince(events, since);
  });
}

/** Ids of the pool messages a settled turn was given. */
export function toldMessageIds(events: readonly WaveEvent[]): Set<string> {
  return new Set(events.flatMap((event) => (event.kind === "told" ? (event.messages ?? []) : [])));
}
