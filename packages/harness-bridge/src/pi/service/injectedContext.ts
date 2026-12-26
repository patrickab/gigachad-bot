// Operation group of injected context: `injectContext` into a running or idle session (capabilities `injectContext`,
// `idleContext`, contract `engine-setup-and-injection`), stored as the `harness-bridge.injected-context` custom
// message of contract `pi-engine-seams` ("Identity"), which the reader maps to the `context_injected` item.
// - Pi gets it through the engine's extension command (`INJECT_COMMAND`, `piExtension.ts`), by delivery:
//   - Running turn: steered into its run, once Pi's `agent_start` showed that run began (between the turn marker and
//     the prompt it would land before the turn's user message). Answers that turn; the item's `turn` is it. A turn
//     that ends before its run began does not take it: interrupted, it is kept without a turn, else delivered anew
//   - Interrupt on its way (`RunningTurn.isInterruptRequested`): never sent into that turn, kept without a turn once it
//     ended. Trap: Pi may be idle again before the service took its `agent_settled`, and the inject command then
//     starts a new run of the stopped turn. An injection into a running turn is judged as it arrives, without a read
//     before: a read could outlast the whole interrupt, and the injection would find an idle session
//   - Idle, `react: true`: a turn of its own (`Sessions.runTurn`) whose marker is followed by the injection, no user
//     message. Idle, `react: false`: appended without a run through `Sessions.writeThroughPi`, so refused `conflict` /
//     `open_elsewhere` as a turn start is; answers once its item is announced
// - Never lost, never given twice: an injection steered into a run is unread until Pi's `message_end` of it (matched
//   by its details: equal ones are interchangeable). When the run's turn ended, every unread one is delivered again:
//   - The turn ended `interrupted`, or an interrupt's `clear_queue` dropped it
//     (`TurnControl.onDroppingUnreadCustomMessages`): kept in the conversation without a turn, whatever `react` says.
//   - Otherwise (an error, a process exit): as on an idle session at that moment. A Pi still holding it in its queue
//     either reads it in a turn already running again, or has its queue emptied first
//   - A redelivered injection keeps the details it was stored with, so its item keeps its `turn`
//   - The next one is delivered once this one was handed to Pi, not once read: an interrupt has to find them all
// - The unread list lives in the service's memory: a service restart forgets injections a run had not read yet
// - With a `key` (`injectContextOnce`, a method of its own: an older service rejects it `outdated`) the call answers
//   once the session file holds the injection, so repeating it after any crash gives it once:
//   - The file is the only record: its entries' details hold the key, on every branch (`isHeld`). It is asked as the
//     call arrives, and again right before each write: a Pi left behind by a killed service may have written meanwhile,
//     and is gone or refused `open_elsewhere` once the writer lock is held
//   - One that opens a turn is tracked unread too. When that turn ends without it the call rejects, instead of starting
//     turn after turn in a Pi that cannot run; an interrupted one is kept in the conversation
//   - Invariant: a call rejects only when its injection is under way no more, since the next call with the key starts anew
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `INJECTED_CONTEXT_METHODS`. Builds on
// `sessions.ts` (turns, live sessions, writer lock), `liveSession.ts` (Pi events, requests) and `turnControl.ts`.
import {
  EngineError,
  type InjectedContext,
  type InjectionOutcome,
  type InjectResult,
  type SessionId,
  type TurnId,
  type TurnResult,
} from "harness-bridge";

import { encodeTurnId, newTurnKey } from "../ids";
import { INJECT_COMMAND, type InjectCommandInput, type InjectDelivery } from "../piExtension";
import type { PiRecord } from "../piProcess";
import type { PiEntry } from "../sessionFile";
import { INJECTED_CONTEXT_TYPE } from "../transcriptItems";
import { INJECTED_CONTEXT_METHODS, OPERATIONS } from "../wire/operations";
import type { LiveSession, TurnPrompt } from "./liveSession";
import type { OperationGroup } from "./sessionMethods";
import type { RunningTurn, Sessions } from "./sessions";
import type { TurnControl } from "./turnControl";
import { isPlainObject, sourceOf } from "../../values";

/** How often the file is asked for an idle append that Pi holds back. */
const HELD_BACK_POLL_MS = 100;
const OUTCOMES: ReadonlySet<string> = new Set<InjectionOutcome>(["info", "success", "warning", "error"]);

/** The stored record's details: the injection's fields verbatim and the key of the turn its item belongs to. */
type InjectionDetails = { turn: string } & InjectedContext;

/** An injection given to the run of turn `runningTurnKey` that Pi has not read yet. */
type UnreadInjection = {
  details: InjectionDetails;
  runningTurnKey: string;
  isDroppedByInterrupt: boolean;
  /** For one that opens the turn: settles as the turn's start does. */
  turnStart?: Promise<TurnId>;
  /** With a key: settles once the session file holds the injection, or it is under way no more. */
  stored: ReturnType<typeof Promise.withResolvers<InjectResult>>;
};

/**
 * How a delivery treats the session. `details`: those of an injection Pi was given and did not read, kept as stored.
 * `isKept`: an interrupt overtook the injection, so it never starts a turn. `onHandedOver`: called once the injection
 * is on its way into a turn, whose answer may wait for the agent to read it.
 */
type DeliveryOptions = { details?: InjectionDetails; isKept: boolean; onHandedOver?: () => void };

const HELD: InjectResult = { into: "held" };

const injectedContextGroup: OperationGroup = {
  ...OPERATIONS.injectedContext,
  register: ({ service, sessions, turnControl }) => {
    const injections = new InjectedContexts(sessions, turnControl);
    service.registerMethod(INJECTED_CONTEXT_METHODS.injectContext, ({ id, ...input }) => injections.inject(id, input));
    service.registerMethod(INJECTED_CONTEXT_METHODS.injectContextOnce, ({ id, ...input }) =>
      injections.injectOnce(id, input),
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
  /** The answers of the keyed injections under way, by session and key: a call with the same key joins. */
  private readonly keyedUnderWay = new Map<string, Promise<InjectResult>>();

  constructor(
    private readonly sessions: Sessions,
    turnControl: TurnControl,
  ) {
    sessions.onLiveSessionStarted((live) => live.observe((event) => this.takePiEvent(live, event)));
    sessions.onTurnEnded((id) => this.runStartedTurnKeys.delete(id));
    sessions.onSessionDeleted((id) => {
      for (const { stored } of this.unreadOf(id)) stored.reject(new EngineError("not_found", `Session ${id} was deleted`));
      this.unreadBySession.delete(id);
      this.runStartedTurnKeys.delete(id);
      this.runStartWaiters.delete(id);
    });
    turnControl.holdSteersWhile((id) => this.unreadOf(id).length > 0);
    turnControl.onDroppingUnreadCustomMessages((id) => {
      for (const unread of this.unreadOf(id)) unread.isDroppedByInterrupt = true;
    });
  }

  async inject(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    // A running turn proves the session exists
    if (this.sessions.runningTurnOf(id) === undefined) await this.sessions.getSession(id);
    return this.deliver(id, validInjection(input), { isKept: false });
  }

  /** As `inject`, for an injection with a `key`: adds it unless the session file holds it, and answers once it does. */
  async injectOnce(id: SessionId, input: InjectedContext & { key: string }): Promise<InjectResult> {
    const context = validInjection(input);
    const callKey = JSON.stringify([id, input.key]);
    const underWay = this.keyedUnderWay.get(callKey);
    if (underWay !== undefined) return underWay;
    const runningAtArrival = this.sessions.runningTurnOf(id);
    const injected = this.deliverUnlessHeld(id, context, runningAtArrival).finally(() => this.keyedUnderWay.delete(callKey));
    this.keyedUnderWay.set(callKey, injected);
    return injected;
  }

  /** `runningAtArrival`: judged after the read of the file, so an interrupt that outran the read still counts. */
  private async deliverUnlessHeld(
    id: SessionId,
    context: InjectedContext,
    runningAtArrival: RunningTurn | undefined,
  ): Promise<InjectResult> {
    if (await this.isHeld(id, context.key)) return HELD;
    return this.deliver(id, context, { isKept: false }, runningAtArrival);
  }

  /**
   * Delivers into the session as it is now: its running turn, else a turn of its own or the idle conversation. With a
   * key it answers once the session file holds the injection.
   */
  private async deliver(
    id: SessionId,
    context: InjectedContext,
    options: DeliveryOptions,
    running = this.sessions.runningTurnOf(id),
  ): Promise<InjectResult> {
    if (running !== undefined) {
      const details = options.details ?? { turn: running.key, ...context };
      const steered = await this.steerInto(id, running, details);
      if (steered === "held") return HELD;
      if (steered !== "ended") {
        options.onHandedOver?.();
        return context.key === undefined ? { into: "running", turn: running.id } : steered.stored.promise;
      }
      const { status } = await running.result;
      const isInterrupted = running.isInterruptRequested || status === "interrupted";
      return this.deliver(id, context, { ...options, isKept: options.isKept || isInterrupted });
    }
    const startKey = newTurnKey();
    const details = options.details ?? { turn: startKey, ...context };
    const isStartingTurn = context.react && !options.isKept;
    if (isStartingTurn) {
      const prompt = injectPrompt("start", details);
      if (context.key !== undefined) {
        const stored = this.startTurnOnce(id, startKey, prompt, details);
        options.onHandedOver?.();
        return stored;
      }
      return { into: "started", turn: await this.sessions.runTurn(id, startKey, prompt) };
    }
    return this.appendIdle(id, details);
  }

  /** Starts the turn `startKey` with `details`, unless the file holds its key by then; answers once the file does. */
  private startTurnOnce(id: SessionId, startKey: string, prompt: TurnPrompt, details: InjectionDetails): Promise<InjectResult> {
    const isStillWanted = async () => !(await this.isHeld(id, details.key));
    const turnStart = this.sessions.runTurn(id, startKey, prompt, isStillWanted);
    // Its failure is told by `stored`, once the turn ended
    turnStart.catch(() => {});
    // `runTurn` recorded the turn in its synchronous step
    const opened = this.sessions.runningTurnOf(id)!;
    const unread = newUnread(details, opened, turnStart);
    this.trackUnread(id, opened, unread);
    return unread.stored.promise;
  }

  /** Steers `details` into the run of `running`; `ended` when that turn ended or was interrupted before it got there. */
  private async steerInto(
    id: SessionId,
    running: RunningTurn,
    details: InjectionDetails,
  ): Promise<UnreadInjection | "held" | "ended"> {
    while (true) {
      const runStart = this.nextRunStart(id);
      try {
        const live = this.sessions.liveSessionOf(id);
        const outcome =
          live === undefined ? "waiting" : await live.inEventOrder(() => this.steerNow(live, running, details));
        if (outcome !== "waiting") return outcome;
        const isStillRunning = await Promise.race([runStart.started.then(() => true), running.result.then(() => false)]);
        if (!isStillRunning) return "ended";
      } finally {
        runStart.stopWaiting();
      }
    }
  }

  /** Run between two Pi events: sends the steer when the run of `running` is going on and nobody is stopping it. */
  private async steerNow(
    live: LiveSession,
    running: RunningTurn,
    details: InjectionDetails,
  ): Promise<UnreadInjection | "waiting" | "held" | "ended"> {
    const isTurnInPi = live.activeTurnKey === running.key;
    const isTurnRecorded = this.sessions.runningTurnOf(live.id)?.key === running.key;
    if (!isTurnInPi) return isTurnRecorded ? "waiting" : "ended";
    if (this.runStartedTurnKeys.get(live.id) !== running.key) return "waiting";
    if (await this.isHeld(live.id, details.key)) return "held";
    // Last, since the interrupt can arrive during the read above
    if (running.isInterruptRequested) return "ended";
    const unread = newUnread(details, running);
    this.trackUnread(live.id, running, unread);
    try {
      await live.request(injectCommand("running", details));
    } catch (error) {
      this.removeUnread(live.id, unread);
      throw error;
    }
    return unread;
  }

  /** Adds `details` to the idle session's conversation without a run; resolves once its item is announced. */
  private appendIdle(id: SessionId, details: InjectionDetails): Promise<InjectResult> {
    return this.sessions.writeThroughPi(id, async (live) => {
      if (await this.isHeld(id, details.key)) return HELD;
      await live.request(injectCommand("idle", details));
      // Pi emits the appended message before it answers the command: taken once the events before now are.
      await live.inEventOrder(async () => {});
      if (details.key !== undefined) await this.untilHeld(live, details.key);
      return { into: "idle" };
    });
  }

  /** Resolves once the file holds `key`: Pi holds an idle append back while a run it started by itself goes on. */
  private async untilHeld(live: LiveSession, key: string): Promise<void> {
    while (true) {
      const { isStreaming } = await live.request<{ isStreaming: boolean }>({ type: "get_state" });
      if (await this.isHeld(live.id, key)) return;
      if (!isStreaming) throw notStored(live.id);
      await Bun.sleep(HELD_BACK_POLL_MS);
    }
  }

  /** Whether the session file holds an injection with `key`, on whichever branch; never for one without a key. */
  private async isHeld(id: SessionId, key: string | undefined): Promise<boolean> {
    if (key === undefined) return false;
    const { file } = await this.sessions.sessionOnDisk(id);
    const { entries } = await this.sessions.sessionFiles.read(file);
    return entries.some((entry) => injectionKeyOf(entry) === key);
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
   * `interrupted` or an interrupt's `clear_queue` dropped it. Any other may still be in Pi's queue: a run going on
   * reads it, else the queue is emptied first so it is given once. One with a key that opened the turn is not started
   * again: its call rejects.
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
        for (const unread of mayBeQueued) {
          this.trackUnread(id, running, { ...unread, runningTurnKey: running.key, turnStart: undefined });
        }
        undelivered = left.filter((unread) => unread.isDroppedByInterrupt);
      } else {
        await live.request({ type: "clear_queue" }).catch((error: unknown) => {
          for (const { stored } of left) stored.reject(error);
          throw error;
        });
      }
    }
    for (const unread of undelivered) await this.redeliver(id, unread, isInterrupted || unread.isDroppedByInterrupt);
  }

  /** Delivers `unread` anew, whose turn ended; resolves once it is handed over or done with. */
  private redeliver(id: SessionId, unread: UnreadInjection, isKept: boolean): Promise<void> {
    const handedOver = Promise.withResolvers<void>();
    const options = { details: unread.details, isKept, onHandedOver: handedOver.resolve };
    void this.answerRedelivered(id, unread, options).finally(handedOver.resolve);
    return handedOver.promise;
  }

  /** A failure is logged and told to a call that waits for `unread`; never rejects. */
  private async answerRedelivered(id: SessionId, unread: UnreadInjection, options: DeliveryOptions): Promise<void> {
    const { details, turnStart, stored } = unread;
    const { turn: _turn, ...context } = details;
    try {
      if (turnStart !== undefined && !options.isKept) {
        await turnStart;
        throw notStored(id);
      }
      stored.resolve(await this.deliver(id, context, options));
    } catch (error) {
      stored.reject(error);
      console.error(`Pi session ${id}: an unread injected context was not delivered:`, error);
    }
  }

  private async takePiEvent(live: LiveSession, event: PiRecord): Promise<void> {
    if (event.type === "agent_start") return this.noteRunStart(live);
    if (event.type !== "message_end") return;
    const message = event.message as { role?: string; customType?: string; details?: unknown } | undefined;
    const isInjection = message?.role === "custom" && message.customType === INJECTED_CONTEXT_TYPE;
    if (!isInjection) return;
    const readDetails = JSON.stringify(message.details);
    const read = this.unreadOf(live.id).find((unread) => JSON.stringify(unread.details) === readDetails);
    if (read === undefined) return;
    this.removeUnread(live.id, read);
    if (read.details.key !== undefined) await this.answerRead(live.id, read, read.details.key);
  }

  /** Answers the call of `read`, which Pi announced, by what the file holds: an append can fail after the event. */
  private async answerRead(id: SessionId, read: UnreadInjection, key: string): Promise<void> {
    const into = read.turnStart === undefined ? "running" : "started";
    try {
      if (!(await this.isHeld(id, key))) throw notStored(id);
      read.stored.resolve({ into, turn: encodeTurnId(id, read.runningTurnKey) });
    } catch (error) {
      read.stored.reject(error);
    }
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

function newUnread(details: InjectionDetails, turn: RunningTurn, turnStart?: Promise<TurnId>): UnreadInjection {
  const stored = Promise.withResolvers<InjectResult>();
  // Nobody waits for one without a key, and an unobserved rejection would end the service
  stored.promise.catch(() => {});
  return { details, runningTurnKey: turn.key, isDroppedByInterrupt: false, turnStart, stored };
}

function injectionKeyOf(entry: PiEntry): unknown {
  const isInjection = entry.type === "custom_message" && entry.customType === INJECTED_CONTEXT_TYPE;
  return isInjection && isPlainObject(entry.details) ? entry.details.key : undefined;
}

function notStored(id: SessionId): EngineError {
  return new EngineError("unavailable", `Pi did not store the injected context in session ${id}; repeat the call`);
}

/** The extension command that hands Pi `details` by `delivery`. */
function injectCommand(delivery: InjectDelivery, details: InjectionDetails): PiRecord {
  return { type: "prompt", message: injectPrompt(delivery, details).text };
}

function injectPrompt(delivery: InjectDelivery, details: InjectionDetails): TurnPrompt {
  const input: InjectCommandInput = { delivery, details };
  return { text: `/${INJECT_COMMAND} ${JSON.stringify(input)}`, images: [] };
}

/** The injection with exactly its contract fields; `invalid_input` for an empty text, summary or key, or a bad field. */
function validInjection(input: InjectedContext): InjectedContext {
  const { text, summary, outcome, react, key } = input;
  if (typeof text !== "string" || text === "") throw new EngineError("invalid_input", "An injected context needs a non-empty text");
  const isOneLineSummary = typeof summary === "string" && summary !== "" && !/[\r\n]/u.test(summary);
  if (!isOneLineSummary) {
    throw new EngineError("invalid_input", "An injected context needs a non-empty summary without line breaks");
  }
  if (key !== undefined && (typeof key !== "string" || key === "")) {
    throw new EngineError("invalid_input", "The key of an injected context must be a non-empty text");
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
  return { text, summary, outcome, source, react, ...(key === undefined ? {} : { key }) };
}
