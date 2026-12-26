// Public types of the message pools: agents that share a pool message each other through one tool.
// Consumes: the engine contract (`src/contract.ts`) and the tool server's `Tool` type, types only.
// Provides: what the owner of the pools implements (`PoolOwner`) and what it gets back (`MessagePools`); exported as
// `harness-bridge/message-pools` through `index.ts`.
// harness-bridge stores and delivers the messages; the owner only says who is in the pools.
import type { Json, SessionId } from "../contract";
import type { Tool } from "../tools/types";

/** Stands for whoever is in charge of something; the session behind it may change. Unique in one store. */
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
  /** true: this member may be asked without a default, which may pause the asker. Seen from the viewer. */
  isAboveViewer: boolean;
  /** true: left out of a listing without a query; a query still finds it and it stays reachable. */
  isListedOnQueryOnly?: boolean;
};

export type Standing =
  | { state: "member" }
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

/** `Omit` that keeps a union a union. */
export type DistributiveOmit<Union, Key extends PropertyKey> = Union extends unknown ? Omit<Union, Key> : never;

/** A message the owner's program writes itself. `id`: a UUID of its own, with which it can repeat the call safely. */
export type NewPoolMessage = DistributiveOmit<Exclude<PoolMessage, { kind: "returned" }>, "id" | "at"> & { id?: MessageId };

/**
 * Implemented by the consumer. Computed at each call; harness-bridge stores none of it.
 * - `seatsOf`, `members` and `standing` agree with each other; `standing` answers `member` for every address in
 *   `members`
 * - They reject when the truth cannot be found out, instead of answering empty or `ended`
 * - For a post the owner fetches with `pending`, stores the message id together with the state it changes in one step,
 *   then calls `confirm`. After a crash between the two, `pending` answers the message again; the stored id tells that
 *   it was handled
 * - The owner resolves the session behind a post each time it starts a turn, never once for all
 */
export interface PoolOwner {
  /** The pools `session` is in now, [] for none. At most one seat per pool. */
  seatsOf(session: SessionId): Promise<Seat[]>;
  /** All present members of `pool`, the viewer included, in the order a listing shows them. */
  members(pool: string, viewer: Address): Promise<PoolMember[]>;
  standing(pool: string, address: Address): Promise<Standing>;
  /**
   * Reacts to a stored message, e.g. pauses work until a question is answered.
   * - Called for every stored message of every kind, `returned` included, in the order stored
   * - The first call happens before the tool answers, so a pause stands before the asker goes on
   * - A rejection is logged and does not fail the sender; the call is repeated until it resolves, also after a restart.
   *   So it may come twice for one id: it must be idempotent by `message.id`
   * - A pause is allowed only for `question` with `default: null`; the `answer` naming it ends the pause
   * - It calls neither a tool of the pool nor `post`: it would wait for itself
   */
  onStored?(message: PoolMessage): Promise<void>;
}

/**
 * The open pools of one message store. They belong to one tool server at most, which delivers to sessions; without one
 * everything works except reaching sessions addressed by their own id.
 * - Stored before the tool or `post` answers: a message whose id was answered survives a crash and a restart
 * - One inbox per address across its pools. A message reaches its address only after every earlier one there was
 *   delivered, returned or confirmed
 * - A plain session is woken with its message. A message to a post is never pushed: only `pending` and `confirm` move
 *   it
 * - Before each delivery attempt and before each `pending` answer, `standing` is asked. For `ended` and `unknown` the
 *   undelivered messages go back to their sender as `returned`, once each; a `returned` one whose sender also ended is
 *   dropped and logged
 * - A failed attempt keeps the message and is repeated, at least once a minute
 * - Undelivered messages are never pruned. Delivered ones, open questions included, stay readable and answerable for
 *   30 days at least
 */
export interface MessagePools {
  /**
   * The one tool through which agents use their pools. `name` is the tool's name; hints to agents use it. Called once;
   * several tool servers of the process may serve what it answers.
   */
  tool(options: { name: string }): Tool;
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
  /**
   * What an agent reads of `message`, the same text the pools deliver to sessions, how to reply included; `summary`:
   * one line for people. `invalid_input` before `tool` was called, as the text names the tool.
   */
  textOf(message: PoolMessage): Promise<{ text: string; summary: string }>;
  /** Undelivered messages of a post, oldest first. */
  pending(post: PostAddress): Promise<PoolMessage[]>;
  /** Records messages of `post` as delivered. Idempotent; an id that is none of this post's rejects and records nothing. */
  confirm(post: PostAddress, messages: MessageId[]): Promise<void>;
  /**
   * The owner says that `address` ended or its standing changed: its undelivered messages are looked at now.
   * A hint for speed: correctness must not depend on it.
   */
  standingChanged(address: Address): void;
  /** Ends delivery; idempotent. Everything stored stays. */
  close(): Promise<void>;
}
