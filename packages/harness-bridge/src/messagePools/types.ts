// Public types of the message pools: agents that share a pool message each other through one tool. The owner of the
// pools implements `PoolOwner` and gets `MessagePools` back.
import type { Json, SessionId } from "../contract";
import type { Tool, ToolContext } from "../tools/types";

/**
 * Stands for whoever is in charge of something, unique in one store. The session behind it may change: the owner looks
 * it up each time it starts a turn.
 */
export type PostAddress = `post:${string}`;
/** A plain session is addressed by its own id. No session id starts with `post:`. */
export type Address = SessionId | PostAddress;
export type MessageId = string & { readonly __messageId: unique symbol };

export type Pool = { name: string; purpose: string };

/** What a session is in a pool. */
export type Seat = { pool: Pool; address: Address };

export type PoolMember = {
  address: Address;
  /** Shown to agents and accepted as recipient; null: only the address names it. */
  name: string | null;
  /** When and why to contact this member. */
  role: string;
  /** One line of present facts, e.g. folder and state. */
  detail?: string;
  /** Whether the viewer may ask this member without a default, which may pause the viewer. */
  isAboveViewer: boolean;
  /** Left out of a listing without a query; a query still finds it and it stays reachable. */
  isListedOnQueryOnly?: boolean;
};

export type Standing =
  /**
   * `isReachedInTurnOnly`: a message starts no turn in this session. One that finds no running turn, or that its turn ends
   * without reading, goes back to its sender.
   */
  | { state: "member"; isReachedInTurnOnly?: boolean }
  /** `inCharge`: who to contact instead, null when nobody. */
  | { state: "ended"; inCharge: Address | null }
  /** The owner knows no such address in this pool. */
  | { state: "unknown" };

export type PoolMessage = {
  id: MessageId;
  /** Name of the pool. */
  pool: string;
  from: Address;
  to: Address;
  /** When it was stored, ISO 8601 UTC. */
  at: string;
  text: string;
  data?: Json;
} & (
  | { kind: "message" }
  /** `default`: what the asker does until answered. null: a question upwards without one, which may pause the asker. */
  | { kind: "question"; default: string | null }
  | { kind: "answer"; question: MessageId }
  /** `text` and `data` of message `original`, which `from` never received, back at its sender. */
  | { kind: "returned"; original: MessageId; inCharge: Address | null }
);

/** A stored message with what became of it. */
export type MessageRecord = {
  message: PoolMessage;
  /** null: still undelivered. */
  outcome: "delivered" | "returned" | "dropped" | null;
  /** When it left its inbox, ISO 8601 UTC. */
  settledAt: string | null;
};

/** `Omit` that keeps a union a union. */
export type DistributiveOmit<Union, Key extends PropertyKey> = Union extends unknown ? Omit<Union, Key> : never;

/** A message the owner's program writes itself. `id`: a UUID of its own, with which it can repeat the call safely. */
export type NewPoolMessage = DistributiveOmit<Exclude<PoolMessage, { kind: "returned" }>, "id" | "at"> & { id?: MessageId };

/**
 * Says who is in the pools; asked at each use. `seatsOf`, `members` and `standing` agree with each other, and reject
 * when the truth cannot be found out instead of answering empty or `ended`.
 */
export interface PoolOwner {
  /** The pools `session` is in now, [] for none. At most one seat per pool. */
  seatsOf(session: SessionId): Promise<Seat[]>;
  /** All present members of `pool`, the viewer included, in the order a listing shows them. */
  members(pool: string, viewer: Address): Promise<PoolMember[]>;
  /**
   * `member` for every address in `members`. `ended` and `unknown` send the undelivered messages of `address` in this
   * pool back to their senders.
   */
  standing(pool: string, address: Address): Promise<Standing>;
  /**
   * Reacts to a stored message of any kind, e.g. pauses work until a question is answered. First calls come in the
   * order stored.
   * - The sender's call waits for the first call, so a pause stands before the asker goes on
   * - A rejection does not fail the sender. The call is repeated until it resolves, also after a restart, so it must be
   *   idempotent by `message.id`
   * - A pause is allowed only for a `question` with `default: null`; the `answer` naming it ends the pause
   * - It may call `pending`, but neither the pools' tool nor `post`: it would wait for itself
   */
  onStored?(message: PoolMessage): Promise<void>;
}

/** A tool that needs only the calling session, so the program can also call it itself, without a tool server. */
export type PoolTool = Omit<Tool, "call"> & {
  call(input: Parameters<Tool["call"]>[0], context: Pick<ToolContext, "session">): ReturnType<Tool["call"]>;
};

/**
 * The open pools of one message store. What the tool or `post` answered as stored survives a crash and a restart.
 * - A plain session is woken with its message, for which the pools need a tool server; a message to a post waits for
 *   `pending` and `confirm`
 * - Each address gets its messages in the order stored, across its pools. A failed attempt is repeated at least once a
 *   minute
 * - What an address can no longer receive goes back to its sender as `returned`, once; it is dropped and logged when
 *   the sender ended too
 * - Undelivered messages are kept without limit; delivered ones, open questions included, stay readable and answerable
 *   for 30 days at least
 */
export interface MessagePools {
  /** The tool through which agents use their pools. Several tool servers of the process may serve it. */
  readonly tool: PoolTool;
  /**
   * Stores a message the program itself writes and resolves once its first `onStored` call ended.
   * - An `id` the store already holds stores nothing and answers the stored message, whatever else the call says
   * - An `answer` closes its question in the same step; `conflict` when that is not open
   * - Membership is not checked: what a recipient that ended or is unknown cannot get goes back to `from`
   * - `unavailable` says in its text whether the message is stored
   */
  post(message: NewPoolMessage): Promise<PoolMessage>;
  /** Questions to `address` that have no answer and did not go back, oldest first, delivered or not. */
  openQuestions(address: Address): Promise<Extract<PoolMessage, { kind: "question" }>[]>;
  /** Every post that has undelivered messages now. */
  pendingPosts(): Promise<PostAddress[]>;
  /** Every message still stored, oldest first: for figures about the pools. */
  history(): Promise<MessageRecord[]>;
  /** What an agent reads of `message`, how to reply included; `summary`: one line for people. */
  textOf(message: PoolMessage): Promise<{ text: string; summary: string }>;
  /**
   * Undelivered messages of a post, oldest first. Answers them again until they are confirmed: store their ids in one
   * step with the state they change, then `confirm`. Rejects when the owner cannot tell the post's standing.
   */
  pending(post: PostAddress): Promise<PoolMessage[]>;
  /** Whether `message` went back more than a day after it was stored: whoever serves its post starts no turn for it. */
  isLateReturn(message: PoolMessage): boolean;
  /** Records messages of `post` as delivered. Idempotent; an id that is none of this post's rejects and records nothing. */
  confirm(post: PostAddress, messages: MessageId[]): Promise<void>;
  /** A hint that the standing of `address` changed, so that its undelivered messages are looked at now instead of later. */
  standingChanged(address: Address): void;
  /** Ends delivery; idempotent. Everything stored stays. */
  close(): Promise<void>;
}
