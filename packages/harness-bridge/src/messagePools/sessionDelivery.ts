// The seam between the message pools and the tool server (`src/tools`), over which messages reach sessions.
// Consumes: `SessionTransport`, implemented by the tool server.
// Provides: `SessionDelivery`, implemented by the pools, and the registry that joins it to their `MessagePools`.
// The registry is private to this module, so that `MessagePools` shows its consumers nothing of the delivery.
import { EngineError, type SessionId } from "../contract";
import type { MessagePools } from "./types";

/** What the tool server offers the pools for reaching sessions. */
export interface SessionTransport {
  /** The tool server's name, the source of what is injected. */
  readonly serverName: string;
  /** Whether `session` holds a bound grant, so that the engine reaches it. May change at any time. */
  isEngineSession(session: SessionId): boolean;
  /** Sends `message` on every open event stream of `session`; without one, or after the server closed, does nothing. */
  offer(session: SessionId, message: OfferedMessage): void;
}

/** The data of a `message` event (contract `outside-session-messages`). */
export type OfferedMessage = { id: string; text: string; summary: string };

/**
 * What the pools offer the tool server.
 * - A session id that starts with `post:` is no session: its stream is offered nothing and `confirm` answers `unknown`
 * - `streamOpened` and `confirm` never throw for a session the pools do not know: nothing is offered, `unknown`
 */
export interface SessionDelivery {
  /** Starts delivering to sessions; called once, when the server listens. A second call throws. */
  start(transport: SessionTransport): void;
  /** A stream of `session` opened: its oldest undelivered message is offered now, also when it was offered before. */
  streamOpened(session: SessionId): void;
  /**
   * Records message `id` as delivered to `session`, durable once it returns. `unknown`: no such message of this
   * session, or it went back. Throws when the store cannot write: the client repeats.
   */
  confirm(session: SessionId, id: string): "recorded" | "unknown";
  /** The server closes: no transport call and no new injection after this; what is stored stays. Idempotent, harmless after the pools closed. */
  stop(): void;
}

const deliveries = new WeakMap<MessagePools, SessionDelivery>();

/** Joins `delivery` to `pools`; called where the pools are made. */
export function registerSessionDelivery(pools: MessagePools, delivery: SessionDelivery): void {
  deliveries.set(pools, delivery);
}

/** Throws `EngineError` `invalid_input` for pools `openMessagePools` did not make. */
export function sessionDeliveryOf(pools: MessagePools): SessionDelivery {
  const delivery = deliveries.get(pools);
  if (delivery === undefined) throw new EngineError("invalid_input", "these message pools were not made by openMessagePools");
  return delivery;
}
