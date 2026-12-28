/**
 * How every process of the factory reads and writes pool messages (contract factory-pools, "The client"): each call is
 * a request to the one holder (`message-host.ts`) in the tool server's process, which is started when none runs.
 * - Never call it from within a kind of pool: the holder would wait for itself
 * - A call that meets the end of a tool server is repeated at its successor. `postMessage` and `say` give the message
 *   its id before the first attempt, so it is stored once; a pool tool call that may have reached the old server is
 *   not repeated, as its message has no id of ours
 * - Failures are `FactoryError`; `failed` never means "no messages"
 * - Whoever fetches a post stores the message ids together with the state they change before it confirms them
 */
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import type { Address, MessageId, NewPoolMessage, PoolMessage, PostAddress } from "harness-bridge/message-pools";
import { errorText, FactoryError } from "../base/util.ts";
import type { MessageHost, MessageRequest, MessageTrace, PendingMessage } from "./message-host.ts";
import type { FactoryMessageData } from "./messages.ts";
import { control, ToolServerGoneError, toolServerPaths } from "./tool-server.ts";

export type PoolQuestion = Extract<PoolMessage, { kind: "question" }>;

/** A change of servers costs one or two attempts; more means that the server keeps dying. */
const MAX_ATTEMPTS = 5;

let hostOfThisProcess: Pick<MessageHost, "answer"> | null = null;

/** The client of this process talks to `host` instead of the tool server; null: the tool server again. For tests. */
export function pointClientAt(host: Pick<MessageHost, "answer"> | null): void {
  hostOfThisProcess = host;
}

/** Undelivered messages of `post`, oldest first, each with what its agent reads. */
export function pendingMessages(post: PostAddress): Promise<PendingMessage[]> {
  return ask({ op: "pendingMessages", post });
}

/** Records messages of `post` as delivered; idempotent. */
export async function confirmMessages(post: PostAddress, ids: MessageId[]): Promise<void> {
  await ask({ op: "confirmMessages", post, ids });
}

export function postMessage(message: NewPoolMessage): Promise<PoolMessage> {
  const id = message.id ?? (randomUUID() as string as MessageId);
  return ask({ op: "postMessage", message: { ...message, id } });
}

/** Questions to `to` that have no answer and did not go back, oldest first, delivered or not. */
export function openQuestions(to: Address): Promise<PoolQuestion[]> {
  return ask({ op: "openQuestions", to });
}

/**
 * Every post with undelivered messages. One whose messages all go back when fetched is listed too. Every look asks
 * this, so it starts no tool server on a machine that never stored a message.
 */
export async function pendingPosts(): Promise<PostAddress[]> {
  if (!hasStore()) return [];
  return ask({ op: "pendingPosts" });
}

/** Every message still stored, oldest first; like `pendingPosts` it starts no tool server without a store. */
export async function messageHistory(): Promise<MessageTrace[]> {
  if (!hasStore()) return [];
  return ask({ op: "messageHistory" });
}

function hasStore(): boolean {
  return hostOfThisProcess !== null || existsSync(toolServerPaths().messages);
}

/** Someone ended, or who is in charge changed. A hint for speed: correctness never depends on it. */
export async function standingChanged(address: Address): Promise<void> {
  await ask({ op: "standingChanged", address });
}

/** A call of the pool tool by an agent whose process has no tool server grant; `signal` ends the wait for the answer. */
export function callPoolTool(session: string, input: unknown, signal?: AbortSignal): Promise<{ text: string; isError: boolean }> {
  return ask({ op: "callPoolTool", session, input }, signal);
}

/**
 * What a person or a supervisor says to `to` through a factory action. It answers the open question of `to` to `from`:
 * the one `question` names, else the newest, in that question's pool; without one it is a plain message in `pool`.
 * - `question` null: a plain message although a question is open, as it answers one the pools do not know
 * - `author` absent: the holder of `from` speaks itself
 * - `id`: a derived id, for a takeover that may be repeated. A repeated call stores nothing and answers the stored
 *   message, `answered` null then: a stored answer names its question
 */
export async function say(message: { pool: string; from: PostAddress; to: PostAddress; text: string; author?: "owner" | "supervisor"; question?: MessageId | null; id?: MessageId }): Promise<{ stored: PoolMessage; answered: PoolQuestion | null }> {
  const { pool, from, to, text, author, question, id } = message;
  const earlier = id === undefined ? null : await storedMessage({ id, pool, from, to, text });
  if (earlier !== null) return { stored: earlier, answered: null };

  const answered = question === null ? null : await questionToAnswer(from, to, question);
  const data = author && ({ author } satisfies FactoryMessageData);
  const common = { from, to, text, ...(data && { data }), ...(id && { id }) };
  const stored = await postMessage(
    answered === null ? { kind: "message", pool, ...common } : { kind: "answer", question: answered.id, pool: answered.pool, ...common },
  );
  return { stored, answered };
}

/**
 * What is stored under the id of `draft`, null when nothing is. The pools answer a stored id before they look at the
 * rest, and refuse a new answer to a question that is not open: one that names itself is never stored.
 */
async function storedMessage(draft: { id: MessageId; pool: string; from: PostAddress; to: PostAddress; text: string }): Promise<PoolMessage | null> {
  try {
    return await postMessage({ ...draft, kind: "answer", question: draft.id });
  } catch (error) {
    if (error instanceof FactoryError && error.code === "refused") return null;
    throw error;
  }
}

async function questionToAnswer(from: PostAddress, to: PostAddress, named: MessageId | undefined): Promise<PoolQuestion | null> {
  const questions = (await openQuestions(from)).filter((question) => question.from === to);
  if (named === undefined) return questions.at(-1) ?? null;
  const question = questions.find(({ id }) => id === named);
  if (question === undefined) throw new FactoryError("refused", `${named} is no open question of ${to} to ${from}`);
  return question;
}

/** Asks the holder, again at the next tool server when the one asked ended. */
async function ask<Answer>(request: MessageRequest, signal?: AbortSignal): Promise<Answer> {
  if (hostOfThisProcess !== null) return (await hostOfThisProcess.answer(request)) as Answer;
  for (let attempt = 1; ; attempt += 1) {
    try {
      return (await control({ op: "messages", request }, signal)).result as Answer;
    } catch (error) {
      signal?.throwIfAborted();
      if (!(error instanceof ToolServerGoneError)) throw error instanceof FactoryError ? error : new FactoryError("failed", errorText(error));
      const couldRunTwice = request.op === "callPoolTool" && error.isSent;
      if (couldRunTwice) throw new FactoryError("failed", `${error.message}: whether the call took effect is unknown`);
      if (attempt === MAX_ATTEMPTS) throw error;
    }
  }
}
