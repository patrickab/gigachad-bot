// The seam between the message pools and the tool server, over which messages reach sessions. The delivery of some
// pools is looked up here, so that `MessagePools` shows its consumers nothing of it.
import { EngineError, type SessionId } from "../contract";
import type { MessagePools } from "./types";

/** What the tool server offers the pools for reaching sessions. */
export interface SessionTransport {
  readonly serverName: string;
  /** Whether the engine reaches `session`. May change at any time. */
  isEngineSession(session: SessionId): boolean;
  /** Sends `message` on every open event stream of `session`; without one, or after the server closed, does nothing. */
  offer(session: SessionId, message: OfferedMessage): void;
}

/** The data of a `message` event. */
export type OfferedMessage = { id: string; text: string; summary: string };

/** What the pools offer the tool server. An id that starts with `post:` counts as a session without messages. */
export interface SessionDelivery {
  /** Starts delivering to sessions. A second call throws. */
  start(transport: SessionTransport): void;
  /** Offers the oldest undelivered message of `session`, also when it was offered before. */
  streamOpened(session: SessionId): void;
  /**
   * Records message `id` as delivered to `session`. `unknown`: no such message of this session, or it went back. Throws
   * when the store cannot write.
   */
  confirm(session: SessionId, id: string): "recorded" | "unknown";
  /** Ends delivering to sessions; what is stored stays. Idempotent, also after the pools closed. */
  stop(): void;
}

const deliveries = new WeakMap<MessagePools, SessionDelivery>();

export function registerSessionDelivery(pools: MessagePools, delivery: SessionDelivery): void {
  deliveries.set(pools, delivery);
}

/** Throws `EngineError` `invalid_input` for pools `openMessagePools` did not make. */
export function sessionDeliveryOf(pools: MessagePools): SessionDelivery {
  const delivery = deliveries.get(pools);
  if (delivery === undefined) throw new EngineError("invalid_input", "these message pools were not made by openMessagePools");
  return delivery;
}
