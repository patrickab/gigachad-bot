// The order of the calls of tools marked `inOrder` (./types.ts), per caller: bearer token and session. A harness sends
// the calls of one model turn at once, each as its own HTTP request, so they arrive in any order; their JSON-RPC ids
// keep the order, as Pi's client numbers its requests consecutively in the order it sends them.
// - Every request with an id counts as arrived, whatever it asks, also one that is refused; so does the id a
//   `notifications/cancelled` names
// - A marked call runs once every lower id arrived and the marked calls of lower ids ended. A missing id is given up
//   after `MISSING_ID_TIMEOUT_MS` and not waited for again; a running call is waited for `EARLIER_CALL_TIMEOUT_MS`
// - `initialize` starts a caller's count anew: a new client numbers from 1 under the same token
// - Ids that are no integers keep the order of arrival
import type { RequestId } from "@modelcontextprotocol/sdk/types.js";
import type { SessionId } from "../contract";

const MISSING_ID_TIMEOUT_MS = 2_000;
const EARLIER_CALL_TIMEOUT_MS = 60_000;

/** What the order reads of a message a client posted. */
export type ClientMessage = { id?: unknown; method?: unknown; params?: { requestId?: unknown } };

/** A marked call's place in its caller's order. */
export type Turn = {
  /** Resolves when the call may run; false: cancelled or revoked while waiting, so it must not run. */
  start(signal: AbortSignal): Promise<boolean>;
  /** The call ran or never will. */
  end(): void;
};

type MarkedCall = { id: RequestId; released: Promise<void> };

export class CallOrders {
  private readonly tokens = new Map<string, { revoked: AbortController; sessions: Map<SessionId, CallerOrder> }>();

  /** Counts `message` as arrived; a marked call gets its turn. */
  receive(bearer: string, session: SessionId, message: ClientMessage, isMarkedCall: boolean): Turn | undefined {
    const token = this.tokens.get(bearer) ?? { revoked: new AbortController(), sessions: new Map() };
    this.tokens.set(bearer, token);
    const { id, method } = message;
    if (method === "initialize" && isInteger(id)) {
      token.sessions.set(session, new CallerOrder(id));
      return undefined;
    }
    const order = token.sessions.get(session) ?? new CallerOrder(0);
    token.sessions.set(session, order);
    if (method === "notifications/cancelled") order.arrive(message.params?.requestId);
    const isRequest = method !== undefined && (typeof id === "string" || typeof id === "number");
    if (!isRequest) return undefined;
    order.arrive(id);
    return isMarkedCall ? order.turnOf(id, token.revoked.signal) : undefined;
  }

  /** Drops the token's order and ends its waiting calls. */
  revoke(bearer: string): void {
    this.tokens.get(bearer)?.revoked.abort();
    this.tokens.delete(bearer);
  }
}

class CallerOrder {
  private readonly arrivedAboveGap = new Set<number>();
  private readonly gapWaiters = new Set<{ id: number; resolve: () => void }>();
  private readonly markedCalls = new Set<MarkedCall>();

  /** `gaplessUpTo`: every id up to it arrived or is not waited for. */
  constructor(private gaplessUpTo: number) {}

  arrive(id: unknown): void {
    if (!isInteger(id) || id <= this.gaplessUpTo) return;
    this.arrivedAboveGap.add(id);
    this.closeGaps();
  }

  turnOf(id: RequestId, revoked: AbortSignal): Turn {
    const arrivedEarlier = [...this.markedCalls];
    let release!: () => void;
    const call: MarkedCall = { id, released: new Promise<void>((resolve) => (release = resolve)) };
    this.markedCalls.add(call);
    let releaseTimer: ReturnType<typeof setTimeout> | undefined;
    return {
      start: async (signal) => {
        const stopped = AbortSignal.any([signal, revoked]);
        if (isInteger(id)) {
          const givenUp = AbortSignal.any([stopped, AbortSignal.timeout(MISSING_ID_TIMEOUT_MS)]);
          await settledOrAborted(this.arrivalsBelow(id), givenUp);
          if (!stopped.aborted) this.giveUpBelow(id);
        }
        const earlier = isInteger(id) ? [...this.markedCalls].filter((other) => isInteger(other.id) && other.id < id) : arrivedEarlier;
        await settledOrAborted(Promise.all(earlier.map((other) => other.released)), stopped);
        if (stopped.aborted) return false;
        releaseTimer = setTimeout(release, EARLIER_CALL_TIMEOUT_MS);
        return true;
      },
      end: () => {
        clearTimeout(releaseTimer);
        release();
        this.markedCalls.delete(call);
      },
    };
  }

  private arrivalsBelow(id: number): Promise<void> {
    if (id <= this.gaplessUpTo + 1) return Promise.resolve();
    return new Promise((resolve) => this.gapWaiters.add({ id, resolve }));
  }

  private giveUpBelow(id: number): void {
    this.gaplessUpTo = Math.max(this.gaplessUpTo, id - 1);
    for (const arrived of this.arrivedAboveGap) if (arrived <= this.gaplessUpTo) this.arrivedAboveGap.delete(arrived);
    this.closeGaps();
  }

  private closeGaps(): void {
    while (this.arrivedAboveGap.delete(this.gaplessUpTo + 1)) this.gaplessUpTo += 1;
    for (const waiter of this.gapWaiters) {
      if (waiter.id > this.gaplessUpTo + 1) continue;
      this.gapWaiters.delete(waiter);
      waiter.resolve();
    }
  }
}

function isInteger(id: unknown): id is number {
  return Number.isInteger(id);
}

function settledOrAborted(promise: Promise<unknown>, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const done = () => {
      signal.removeEventListener("abort", done);
      resolve();
    };
    signal.addEventListener("abort", done);
    void promise.then(done);
  });
}
