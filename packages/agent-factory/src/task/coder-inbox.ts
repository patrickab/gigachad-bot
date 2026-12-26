/**
 * How a running host of a coder uses the coder's message pool (contract coder-build, "The runner"): fetches the coder's
 * post, gives the messages to the coder and says which of its questions pauses the task. The same for an engine thread
 * (`thread-task.ts`) and a coder in a Pi of its own; what differs is the `CoderHost` they pass in.
 * - A message's way: its `factory-message` entry, then the coder, then the confirmation, which waits until the coder's
 *   conversation holds the message's id: the entry alone does not prove that the coder got it
 * - After a crash an unconfirmed message comes again. One the coder has read is only confirmed; one with an entry the
 *   coder never got is given again without a second entry
 * - The coder reads, and the entry holds, the client's text of a message. That names the address alone: a line above it
 *   says when the owner or the supervisor spoke through the partner's address
 * - Whether a message starts a task at rest is `takesUp`'s. One that has its entry starts none: an opening or a send that
 *   failed would be repeated for ever. It goes with the next run
 * - Fetches run one after the other, whoever asks for them
 * - A call that cannot reach the pools throws `PoolsUnreachableError`: it never means that nothing waits
 */
import type { MessageId, PoolMessage } from "harness-bridge/message-pools";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { confirmMessages, openQuestions, pendingMessages, type PoolQuestion } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { type FactoryMessageData, messageData } from "../agents/messages.ts";
import type { NoteData } from "../answers.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { takesUp } from "./coder-messages.ts";
import { isResting, type Snapshot } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";
import { type CoderAddresses, type OlderMessage, takeOverMessage, takeOverOutbox } from "./tool-outbox.ts";

export class PoolsUnreachableError extends FactoryError {
  constructor(cause: unknown) {
    super("failed", `the message pools cannot be reached: ${errorText(cause)}`);
  }
}

const AUTHOR_LINES: Record<NonNullable<FactoryMessageData["author"]>, string> = {
  owner: "The owner wrote this message:",
  supervisor: "The supervisor wrote this message:",
};

function textForCoder({ message, text }: PendingMessage): string {
  const { author } = messageData(message);
  return author === undefined ? text : `${AUTHOR_LINES[author]}\n\n${text}`;
}

/** What the inbox needs of the process that runs the coder. */
export interface CoderHost {
  task: Pick<TaskRecord, "id" | "wave">;
  /** The coder's addresses in its pool (`coderSeat` of `wave/coder-seat.ts`); null: its wave was removed. */
  seat(): Promise<CoderAddresses | null>;
  /** The task as its log tells it now; undefined before its start. */
  snapshot(): Snapshot | undefined;
  /** Resumes the paused round or opens a run on the task at rest; false: neither, the messages go with a later run. */
  takeUp(): Promise<boolean>;
  /** Appends the `factory-message` entry and keeps the snapshot in step with it. */
  record(entry: { text: string; message: string }): void;
  /** Gives `text` to the coder of the running task: now, or with its next request. */
  deliver(text: string): void;
  /** The text of every user message the coder's conversation holds; "" when it has none yet. */
  conversation(): Promise<string>;
}

export interface CoderInbox {
  /**
   * Gives the coder what waits and answers it. `mayTakeUp`: whether a task at rest may be started for it; asked right
   * before, as the host's run may have started meanwhile.
   */
  fetch(mayTakeUp: () => boolean): Promise<PoolMessage[]>;
  /** The coder's oldest open question that pauses its task: one to its partner without a default. */
  pausingQuestion(): Promise<PoolQuestion | null>;
  /** Posts what the old tools left in `session`'s outbox (`takeOverOutbox`). */
  takeOverOutbox(session: AgentSession, recordLeft: (note: NoteData) => void): Promise<void>;
  /** Posts a message of an older release, for the next fetch (`takeOverMessage`). */
  takeOverMessage(message: OlderMessage): Promise<void>;
}

/** `unsent`: texts of earlier messages the host has taken back from its engine and sends again itself. */
export function openCoderInbox(host: CoderHost, unsent: readonly string[] = []): CoderInbox {
  const given = new Set<MessageId>();
  let lastFetch: Promise<unknown> = Promise.resolve();

  const isOnItsWay = (id: MessageId): boolean => given.has(id) || unsent.some((text) => text.includes(id));
  const hasEntry = ({ message }: PendingMessage): boolean => host.snapshot()?.handledMessages.includes(message.id) === true;

  async function fetchNow(mayTakeUp: () => boolean): Promise<PoolMessage[]> {
    if (host.snapshot() === undefined) return [];
    const seat = await reach(() => host.seat());
    if (seat === null) return [];
    const waiting = await unreadOf(seat, await reach(() => pendingMessages(seat.post)));
    const fresh = waiting.filter((pending) => !hasEntry(pending));

    const state = host.snapshot()?.state;
    if (state === undefined || state === "merging") return [];
    if (isResting(state)) {
      if (!fresh.some(startsTask) || !mayTakeUp()) return [];
      if (!(await host.takeUp())) {
        fresh.forEach(recordEntry);
        return [];
      }
    }
    return waiting.filter(({ message }) => !isOnItsWay(message.id)).map(give);
  }

  /** `waiting` without the messages the coder has read, which are confirmed. */
  async function unreadOf(seat: CoderAddresses, waiting: PendingMessage[]): Promise<PendingMessage[]> {
    if (!waiting.some(hasEntry)) return waiting;
    const conversation = await host.conversation();
    const isRead = (pending: PendingMessage) => hasEntry(pending) && conversation.includes(pending.message.id);
    const read = waiting.filter(isRead).map(({ message }) => message.id);
    if (read.length > 0) await reach(() => confirmMessages(seat.post, read));
    return waiting.filter((pending) => !isRead(pending));
  }

  function startsTask({ message }: PendingMessage): boolean {
    const { state, questionMessage, at } = host.snapshot()!;
    const task = { state, questionMessage, isWaveTask: host.task.wave !== null, stateAt: at };
    return takesUp(task, message);
  }

  const recordEntry = (pending: PendingMessage): void => host.record({ text: textForCoder(pending), message: pending.message.id });

  function give(pending: PendingMessage): PoolMessage {
    const { message } = pending;
    if (!hasEntry(pending)) recordEntry(pending);
    given.add(message.id);
    host.deliver(textForCoder(pending));
    return message;
  }

  /** null: the task's wave was removed, and its pool with it. */
  const withSeat = async (post: (seat: CoderAddresses) => Promise<void>): Promise<void> => {
    const seat = await host.seat();
    if (seat !== null) await post(seat);
  };

  return {
    fetch(mayTakeUp) {
      const fetched = lastFetch.catch(() => undefined).then(() => fetchNow(mayTakeUp));
      lastFetch = fetched;
      return fetched;
    },
    pausingQuestion: () =>
      reach(async () => {
        const seat = await host.seat();
        if (seat === null) return null;
        const open = await openQuestions(seat.partner);
        return open.find((question) => question.from === seat.post && question.default === null) ?? null;
      }),
    takeOverOutbox: (session, recordLeft) => reach(() => withSeat((seat) => takeOverOutbox(session, host.task.id, seat, recordLeft))),
    takeOverMessage: (message) => reach(() => withSeat((seat) => takeOverMessage(message, host.task.id, seat, host.snapshot()))),
  };
}

async function reach<Answer>(call: () => Promise<Answer>): Promise<Answer> {
  try {
    return await call();
  } catch (error) {
    throw new PoolsUnreachableError(error);
  }
}

/** Records how long a wave's task waited for the answer that ends its pause now; spans are a wave's figures, a lone task has none. */
export async function recordAnswerWait(task: Pick<TaskRecord, "id" | "wave" | "role">, askedAt: string): Promise<void> {
  if (task.wave === null) return;
  await recordRunFact({ fact: "span", wave: task.wave, kind: "answer_wait", agent: `${task.role ?? "coder"}:${task.id}`, startedAt: askedAt, endedAt: new Date().toISOString() });
}
