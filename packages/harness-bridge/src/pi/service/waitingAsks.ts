// The asks of one kind of run hook that Pi waits on until a client decides them, offered to clients by long poll. An ask
// whose turn ended is cancelled in Pi; one whose Pi process ended or whose session was deleted is dropped.
import { EngineError, type SessionId } from "harness-bridge";

import type { NextAskInput } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import { LongPollWaiters } from "./longPoll";
import type { ServiceApi } from "./server";
import type { Sessions } from "./sessions";

type WaitingAsk<Content> = {
  live: LiveSession;
  piRequestId: string;
  turnKey: string;
  /** What the client is asked to decide. */
  content: Content;
  /** Called once the ask waits no longer, for whatever reason. */
  onEnded?: () => void;
};

export class WaitingAsks<Content> {
  /** By request id, in the order Pi asked them. */
  private readonly asks = new Map<string, WaitingAsk<Content>>();
  private readonly pollWaiters = new LongPollWaiters();

  /** `askName` is what an error calls an ask, e.g. `tool call`. */
  constructor(
    api: ServiceApi,
    private readonly sessions: Sessions,
    private readonly askName: string,
  ) {
    sessions.onLiveSessionStarted((live) => void live.exited.then(() => this.endWhere((ask) => ask.live === live)));
    sessions.onTurnEnded((id) => this.cancelOfEndedTurns(id));
    sessions.onSessionDeleted((id) => this.dropOfSession(id));
    api.onStop(() => this.pollWaiters.wakeAll());
  }

  add(ask: WaitingAsk<Content>): void {
    this.asks.set(JSON.stringify([ask.live.id, ask.piRequestId]), ask);
    this.pollWaiters.wakeAll();
  }

  /** The session's first ask the caller is not deciding yet: a long poll, `null` when none came meanwhile. */
  async next(input: NextAskInput): Promise<({ requestId: string } & Content) | null> {
    return this.firstOffered(input) ?? (await this.pollWaiters.wait().then(() => this.firstOffered(input)));
  }

  /** Removes the ask, which the caller then answers. */
  take(requestId: string): WaitingAsk<Content> {
    const ask = this.asks.get(requestId);
    if (ask === undefined) throw new EngineError("not_found", `No ${this.askName} waits on request ${requestId}`);
    this.end(requestId, ask);
    return ask;
  }

  /** Removes the session's asks without an answer to Pi. */
  dropOfSession(id: SessionId): void {
    this.endWhere((ask) => ask.live.id === id);
    this.pollWaiters.wakeAll();
  }

  private firstOffered({ id, deciding }: NextAskInput): ({ requestId: string } & Content) | null {
    for (const [requestId, ask] of this.asks) {
      if (ask.live.id === id && !deciding.includes(requestId)) return { requestId, ...ask.content };
    }
    return null;
  }

  private cancelOfEndedTurns(id: SessionId): void {
    const runningKey = this.sessions.runningTurnOf(id)?.key;
    const cancelled = this.endWhere((ask) => ask.live.id === id && ask.turnKey !== runningKey);
    for (const { live, piRequestId } of cancelled) {
      live.send({ type: "extension_ui_response", id: piRequestId, cancelled: true });
    }
  }

  private endWhere(isEnded: (ask: WaitingAsk<Content>) => boolean): WaitingAsk<Content>[] {
    const ended = [...this.asks].filter(([, ask]) => isEnded(ask));
    for (const [requestId, ask] of ended) this.end(requestId, ask);
    return ended.map(([, ask]) => ask);
  }

  private end(requestId: string, ask: WaitingAsk<Content>): void {
    this.asks.delete(requestId);
    ask.onEnded?.();
  }
}
