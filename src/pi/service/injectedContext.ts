// Operation group of injected context: `injectContext` into a running or idle session (capabilities `injectContext`,
// `idleContext`, contract `engine-setup-and-injection`), stored as the `harness-bridge.injected-context` custom
// message of contract `pi-engine-seams` ("Identity"), which the reader maps to the `context_injected` item.
// - Pi gets it through the engine's extension command (`INJECT_COMMAND`, `piExtension.ts`), by delivery:
//   - Running turn: steered into its run, once Pi's `agent_start` showed that run began (between the turn marker and
//     the prompt it would land before the turn's user message). Answers that turn; the item's `turn` is it. A turn
//     that ends before its run began does not take it: interrupted, it is kept without a turn, else delivered anew
//   - Idle, `react: true`: a turn of its own (`Sessions.runTurn`) whose marker is followed by the injection, no user
//     message. Idle, `react: false`: appended without a run through `Sessions.writeThroughPi`, so refused `conflict` /
//     `open_elsewhere` as a turn start is; answers once its item is announced
// - Never lost, never given twice: an injection steered into a run is unread until Pi's `message_end` of it (matched
//   by its details: equal ones are interchangeable). When the run's turn ended, every unread one is delivered again:
//   - The turn ended `interrupted`, or an interrupt's `clear_queue` dropped it
//     (`TurnControl.onDroppingUnreadCustomMessages`): kept in the conversation without a turn, whatever `react` says. One steered in after that `clear_queue` (an
//     injection racing the interrupt) may still be in Pi's queue, which is emptied first; a turn running by then
//     (none, as a rule) reads it from there
//   - Otherwise (an error, a process exit): as on an idle session at that moment. A Pi still holding it in its queue
//     either reads it in a turn already running again, or has its queue emptied first
//   - A redelivered injection keeps the details it was stored with, so its item keeps its `turn`
// - The unread list lives in the service's memory: a service restart forgets injections a run had not read yet
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `INJECTED_CONTEXT_METHODS`. Builds on
// `sessions.ts` (turns, live sessions, writer lock), `liveSession.ts` (Pi events, requests) and `turnControl.ts`.
import {
  EngineError,
  type InjectedContext,
  type InjectionOutcome,
  type InjectionSource,
  type InjectResult,
  type SessionId,
  type TurnResult,
} from "harness-bridge";

import { newTurnKey } from "../ids";
import { INJECT_COMMAND, type InjectCommandInput, type InjectDelivery } from "../piExtension";
import type { PiRecord } from "../piProcess";
import { INJECTED_CONTEXT_TYPE } from "../transcriptItems";
import type { LiveSession, TurnPrompt } from "./liveSession";
import type { OperationGroup } from "./sessionMethods";
import type { RunningTurn, Sessions } from "./sessions";
import type { TurnControl } from "./turnControl";

/** The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. */
export const INJECTED_CONTEXT_METHODS = {
  injectContext: "context.inject",
} as const;

const OUTCOMES: ReadonlySet<string> = new Set<InjectionOutcome>(["info", "success", "warning", "error"]);

/** The stored record's details: the injection's fields verbatim and the key of the turn its item belongs to. */
type InjectionDetails = { turn: string } & InjectedContext;

/** An injection steered into the run of turn `runningTurnKey` that Pi has not read yet. */
type UnreadInjection = { details: InjectionDetails; runningTurnKey: string; isDroppedByInterrupt: boolean };

/**
 * How a delivery treats the session. `details`: those of an injection Pi was given and did not read, kept as stored.
 * `isKept`: an interrupt overtook the injection, so it never starts a turn.
 */
type Redelivery = { details?: InjectionDetails; isKept: boolean };

const injectedContextGroup: OperationGroup = {
  capabilities: ["injectContext", "idleContext"],
  methods: Object.values(INJECTED_CONTEXT_METHODS),
  register: ({ service, sessions, turnControl }) => {
    const injections = new InjectedContexts(sessions, turnControl);
    service.registerMethod(INJECTED_CONTEXT_METHODS.injectContext, ({ id, ...input }: { id: SessionId } & InjectedContext) =>
      injections.inject(id, input),
    );
  },
};

export default injectedContextGroup;

class InjectedContexts {
  private readonly unreadBySession = new Map<SessionId, UnreadInjection[]>();
  /** The key of the turn whose Pi run last began (`agent_start`), per session. */
  private readonly runStartedTurnKeys = new Map<SessionId, string | null>();
  private readonly runStartWaiters = new Map<SessionId, (() => void)[]>();
  /** Turns whose end is watched for unread injections. */
  private readonly watchedTurns = new Set<string>();

  constructor(
    private readonly sessions: Sessions,
    turnControl: TurnControl,
  ) {
    sessions.onLiveSessionStarted((live) => live.observe((event) => this.takePiEvent(live, event)));
    sessions.onTurnEnded((id) => this.runStartedTurnKeys.delete(id));
    sessions.onSessionDeleted((id) => {
      this.unreadBySession.delete(id);
      this.runStartedTurnKeys.delete(id);
      this.runStartWaiters.delete(id);
    });
    turnControl.onDroppingUnreadCustomMessages((id) => {
      for (const unread of this.unreadOf(id)) unread.isDroppedByInterrupt = true;
    });
  }

  async inject(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    await this.sessions.getSession(id);
    const context = validInjection(input);
    return this.deliver(id, context, undefined);
  }

  /** Delivers into the session as it is now: its running turn, else a turn of its own or the idle conversation. */
  private async deliver(id: SessionId, context: InjectedContext, redelivery: Redelivery | undefined): Promise<InjectResult> {
    const running = this.sessions.runningTurnOf(id);
    if (running !== undefined) {
      const details = redelivery?.details ?? { turn: running.key, ...context };
      if (await this.steerInto(id, running, details)) return { into: "running", turn: running.id };
      const isInterrupted = (await running.result).status === "interrupted";
      const isKept = isInterrupted || redelivery?.isKept === true;
      return this.deliver(id, context, { details: redelivery?.details, isKept });
    }
    const startKey = newTurnKey();
    const details = redelivery?.details ?? { turn: startKey, ...context };
    const isStartingTurn = context.react && redelivery?.isKept !== true;
    if (isStartingTurn) {
      const turn = await this.sessions.runTurn(id, startKey, injectPrompt("start", details));
      return { into: "started", turn };
    }
    await this.appendIdle(id, details);
    return { into: "idle" };
  }

  /** Steers `details` into the run of `running`; answers `false` when that turn ended before it got there. */
  private async steerInto(id: SessionId, running: RunningTurn, details: InjectionDetails): Promise<boolean> {
    while (true) {
      const runStart = this.nextRunStart(id);
      try {
        const live = this.sessions.liveSessionOf(id);
        const outcome =
          live === undefined ? "waiting" : await live.inEventOrder(() => this.steerNow(live, running, details));
        if (outcome !== "waiting") return outcome === "sent";
        const isStillRunning = await Promise.race([runStart.started.then(() => true), running.result.then(() => false)]);
        if (!isStillRunning) return false;
      } finally {
        runStart.stopWaiting();
      }
    }
  }

  /** Run between two Pi events: sends the steer when the run of `running` is going on. */
  private async steerNow(
    live: LiveSession,
    running: RunningTurn,
    details: InjectionDetails,
  ): Promise<"sent" | "waiting" | "ended"> {
    const isTurnInPi = live.activeTurnKey === running.key;
    const isTurnRecorded = this.sessions.runningTurnOf(live.id)?.key === running.key;
    if (!isTurnInPi) return isTurnRecorded ? "waiting" : "ended";
    if (this.runStartedTurnKeys.get(live.id) !== running.key) return "waiting";
    const unread: UnreadInjection = { details, runningTurnKey: running.key, isDroppedByInterrupt: false };
    this.trackUnread(live.id, running, unread);
    try {
      await live.request(injectCommand("running", details));
    } catch (error) {
      this.removeUnread(live.id, unread);
      throw error;
    }
    return "sent";
  }

  /** Adds `details` to the idle session's conversation without a run; resolves once its item is announced. */
  private appendIdle(id: SessionId, details: InjectionDetails): Promise<void> {
    return this.sessions.writeThroughPi(id, async (live) => {
      await live.request(injectCommand("idle", details));
      // Pi emits the appended message before it answers the command: taken once the events before now are.
      await live.inEventOrder(async () => {});
    });
  }

  private trackUnread(id: SessionId, running: RunningTurn, unread: UnreadInjection): void {
    this.unreadOf(id).push(unread);
    if (this.watchedTurns.has(running.id)) return;
    this.watchedTurns.add(running.id);
    const deliverLeftUnread = (result: TurnResult) => {
      this.watchedTurns.delete(running.id);
      return this.deliverUnreadOf(id, running.key, result);
    };
    void running.result
      .then(deliverLeftUnread)
      .catch((error: unknown) => console.error(`Pi session ${id}: an unread injected context was not delivered:`, error));
  }

  /**
   * Delivers again what the run of the ended turn `turnKey` left unread; kept without a turn when the turn ended
   * `interrupted` or an interrupt's `clear_queue` dropped it. One steered after that `clear_queue` may still be in
   * Pi's queue: a run going on reads it, else the queue is emptied first so it is given once.
   */
  private async deliverUnreadOf(id: SessionId, turnKey: string, result: TurnResult): Promise<void> {
    const left = this.unreadOf(id).filter((unread) => unread.runningTurnKey === turnKey);
    if (left.length === 0) return;
    for (const unread of left) this.removeUnread(id, unread);
    const isInterrupted = result.status === "interrupted";
    const live = this.sessions.liveSessionOf(id);
    const mayBeQueued = live === undefined ? [] : left.filter((unread) => !unread.isDroppedByInterrupt);
    let undelivered = left;
    if (live !== undefined && mayBeQueued.length > 0) {
      const running = this.sessions.runningTurnOf(id);
      if (running !== undefined) {
        for (const unread of mayBeQueued) this.trackUnread(id, running, { ...unread, runningTurnKey: running.key });
        undelivered = left.filter((unread) => unread.isDroppedByInterrupt);
      } else {
        await live.request({ type: "clear_queue" });
      }
    }
    for (const { details, isDroppedByInterrupt } of undelivered) {
      const { turn: _turn, ...context } = details;
      await this.deliver(id, context, { details, isKept: isInterrupted || isDroppedByInterrupt });
    }
  }

  private takePiEvent(live: LiveSession, event: PiRecord): void {
    if (event.type === "agent_start") return this.noteRunStart(live);
    if (event.type !== "message_end") return;
    const message = event.message as { role?: string; customType?: string; details?: unknown } | undefined;
    const isInjection = message?.role === "custom" && message.customType === INJECTED_CONTEXT_TYPE;
    if (!isInjection) return;
    const readDetails = JSON.stringify(message.details);
    const read = this.unreadOf(live.id).find((unread) => JSON.stringify(unread.details) === readDetails);
    if (read !== undefined) this.removeUnread(live.id, read);
  }

  private noteRunStart(live: LiveSession): void {
    const turnKey = live.activeTurnKey;
    if (turnKey === null) this.runStartedTurnKeys.delete(live.id);
    else this.runStartedTurnKeys.set(live.id, turnKey);
    const waiters = this.runStartWaiters.get(live.id) ?? [];
    this.runStartWaiters.delete(live.id);
    for (const wake of waiters) wake();
  }

  /** `started` resolves at the session's next `agent_start`; `stopWaiting` drops the waiter when it is not needed. */
  private nextRunStart(id: SessionId): { started: Promise<void>; stopWaiting(): void } {
    const { promise, resolve } = Promise.withResolvers<void>();
    this.runStartWaiters.set(id, [...(this.runStartWaiters.get(id) ?? []), resolve]);
    const stopWaiting = () => {
      const remaining = (this.runStartWaiters.get(id) ?? []).filter((waiter) => waiter !== resolve);
      if (remaining.length === 0) this.runStartWaiters.delete(id);
      else this.runStartWaiters.set(id, remaining);
    };
    return { started: promise, stopWaiting };
  }

  private unreadOf(id: SessionId): UnreadInjection[] {
    const known = this.unreadBySession.get(id);
    if (known !== undefined) return known;
    const created: UnreadInjection[] = [];
    this.unreadBySession.set(id, created);
    return created;
  }

  private removeUnread(id: SessionId, removed: UnreadInjection): void {
    const unread = this.unreadOf(id);
    const index = unread.indexOf(removed);
    if (index !== -1) unread.splice(index, 1);
  }
}

/** The extension command that hands Pi `details` by `delivery`. */
function injectCommand(delivery: InjectDelivery, details: InjectionDetails): PiRecord {
  return { type: "prompt", message: injectPrompt(delivery, details).text };
}

function injectPrompt(delivery: InjectDelivery, details: InjectionDetails): TurnPrompt {
  const input: InjectCommandInput = { delivery, details };
  return { text: `/${INJECT_COMMAND} ${JSON.stringify(input)}`, images: [] };
}

/** The injection with exactly its contract fields; `invalid_input` for an empty text or summary, or a bad field. */
function validInjection(input: InjectedContext): InjectedContext {
  const { text, summary, outcome, react } = input;
  if (typeof text !== "string" || text === "") throw new EngineError("invalid_input", "An injected context needs a non-empty text");
  const isOneLineSummary = typeof summary === "string" && summary !== "" && !/[\r\n]/u.test(summary);
  if (!isOneLineSummary) {
    throw new EngineError("invalid_input", "An injected context needs a non-empty summary without line breaks");
  }
  const source = sourceOf(input.source);
  const isValidRest = typeof outcome === "string" && OUTCOMES.has(outcome) && typeof react === "boolean";
  if (source === undefined || !isValidRest) {
    throw new EngineError(
      "invalid_input",
      "An injected context needs an outcome info, success, warning or error, a boolean react and a source " +
        "{ kind: process | consumer, name } or { kind: toolServer, server }",
    );
  }
  return { text, summary, outcome, source, react };
}

function sourceOf(value: unknown): InjectionSource | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const source = value as Record<string, unknown>;
  const isNamedSource = (source.kind === "process" || source.kind === "consumer") && typeof source.name === "string";
  if (isNamedSource) return { kind: source.kind as "process" | "consumer", name: source.name as string };
  if (source.kind === "toolServer" && typeof source.server === "string") return { kind: "toolServer", server: source.server };
  return undefined;
}
