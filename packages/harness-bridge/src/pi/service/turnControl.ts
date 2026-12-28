// What a user can do to a session's turns through the engine: send, steer or queue a message, take back what is
// pending, interrupt, and await results. A message stays pending here, not in Pi, until the agent takes it.
import { EngineError, type PendingMessage, type SessionId, type StepDecision, type TurnId, type TurnResult, type TurnUsage, type UserContent } from "harness-bridge";
import { currentTrace, runWithTrace } from "perf";

import { decodeTurnId, encodeTurnId, newTurnKey } from "../ids";
import { STEER_OPENING_TITLE, STEP_STOP_ANSWER } from "../piExtension";
import type { PiRecord } from "../piProcess";
import { outputRequestPrompt, splitOutputRequest } from "../structuredOutput";
import type { PiImageBlock } from "../sessionFile";
import { OPERATIONS, TURN_CONTROL_METHODS, type Delivery, type SendInput, type WireImage } from "../wire/operations";
import { piPromptCommand, type LiveSession, type PromptDisposition, type TurnPrompt } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { RunningTurn, Sessions } from "./sessions";

/** A steered `/` command may wait for the user, or for Pi to get idle, which it cannot while it waits at an opening. */
const STEER_TAKE_LIMIT_MS = 1_000;

const INTERRUPTED: TurnResult = { status: "interrupted" };

/** A message the agent has not taken yet. */
type HeldMessage = {
  prompt: TurnPrompt;
  pending: PendingMessage;
  /** The key of the turn it starts if it starts one: a follow-up always, a steer when its turn ended without it. */
  key: string;
  result: ReturnType<typeof Promise.withResolvers<TurnResult>>;
  /** The performance trace of its `send`, under which the turn it starts is recorded. */
  trace: string | undefined;
};

/** One session's pending messages in send order; `handedOver`: the steers Pi got as one prompt and has not read. */
type SessionPending = { held: HeldMessage[]; handedOver: HeldMessage[] };

/** Pi's answer to `clear_queue`: the user texts it dropped. */
type ClearedQueue = { steering: string[]; followUp: string[] };

const turnControlGroup: OperationGroup = {
  ...OPERATIONS.turnControl,
  register: ({ service, turnControl }) => {
    service.registerMethod(TURN_CONTROL_METHODS.send, (input) =>
      turnControl.send(input.id, promptOf(input), input.delivery ?? "send"),
    );
    service.registerMethod(TURN_CONTROL_METHODS.awaitTurn, (input) => turnControl.awaitTurn(input.turn));
    service.registerMethod(TURN_CONTROL_METHODS.sessionUsage, (input) => turnControl.sessionUsage(input.id));
    service.registerMethod(TURN_CONTROL_METHODS.interrupt, (input) => turnControl.interrupt(input.id));
    service.registerMethod(TURN_CONTROL_METHODS.pendingMessages, (input) => turnControl.pendingMessages(input.id));
    service.registerMethod(TURN_CONTROL_METHODS.takeBackPending, (input) =>
      turnControl.takeBackPending(input.id, input.message),
    );
    service.registerMethod(TURN_CONTROL_METHODS.steerPending, (input) =>
      turnControl.steerPending(input.id, input.message),
    );
  },
};

export default turnControlGroup;

function promptOf(input: SendInput): TurnPrompt {
  const text = input.outputSchema === undefined ? input.text : outputRequestPrompt(input.text, input.outputSchema);
  return { text, images: piImagesOf(input.images) };
}

export function piImagesOf(images: WireImage[]): PiImageBlock[] {
  return images.map(({ mimeType, data }) => ({ type: "image", mimeType, data: Buffer.from(data).toString("base64") }));
}

export class TurnControl {
  private keepsSteerOpening: (live: LiveSession, event: PiRecord) => Promise<boolean> = async () => false;
  private readonly pendingBySession = new Map<SessionId, SessionPending>();
  /** What `awaitTurn` gives for turns that never ran. */
  private readonly resultsWithoutTurn = new Map<TurnId, Promise<TurnResult>>();
  private readonly unreadInPiChecks: ((id: SessionId) => boolean)[] = [];
  private readonly droppingCustomMessagesListeners: ((id: SessionId) => void)[] = [];

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
  ) {
    sessions.onTurnEnded((id) => this.startNextHeld(id));
    sessions.onSessionDeleted((id) => {
      this.pendingBySession.delete(id);
      for (const turn of this.resultsWithoutTurn.keys()) {
        if (decodeTurnId(turn).session === id) this.resultsWithoutTurn.delete(turn);
      }
    });
    sessions.onLiveSessionStarted((live) => live.observe((event) => this.takePiEvent(live, event)));
    api.addBusyCheck(() => [...this.pendingBySession.values()].some((pending) => pending.held.length > 0));
  }

  async send(id: SessionId, prompt: TurnPrompt, delivery: Delivery): Promise<TurnId> {
    if (delivery === "send") return this.sessions.send(id, prompt);
    // A running turn proves the session exists
    if (this.sessions.runningTurnOf(id) === undefined) await this.sessions.getSession(id);
    return delivery === "steer" ? this.steer(id, prompt) : this.queue(id, prompt);
  }

  awaitTurn(turn: TurnId): Promise<TurnResult> {
    const { session, key } = decodeTurnId(turn);
    const held = this.pendingBySession.get(session)?.held.find((message) => message.key === key);
    return this.resultsWithoutTurn.get(turn) ?? held?.result.promise ?? this.sessions.awaitTurn(turn);
  }

  /** The summed usage of the session's completed turns, the running one left out. */
  async sessionUsage(id: SessionId): Promise<TurnUsage> {
    const conversation = await this.sessions.conversationOf(id);
    const runningKey = this.sessions.runningTurnOf(id)?.key;
    const endedTurns = conversation.turns().filter((turn) => turn.key !== runningKey);
    return summedUsage(endedTurns.map((turn) => turn.result));
  }

  /** Ends the running turn `interrupted`; drops every pending message first. Idempotent. */
  async interrupt(id: SessionId): Promise<void> {
    // Also waits for the turn of a `send` right before the interrupt, recorded after a read of its own
    if (this.sessions.runningTurnOf(id) === undefined) await this.sessions.getSession(id);
    const running = this.sessions.runningTurnOf(id);
    this.dropPendingMessages(id);
    if (running === undefined) return;
    running.isInterruptRequested = true;
    if (this.sessions.cancelTurnStart(id)) {
      // No file entry names this turn. Recorded only once it ended, so its waiters hear of it after the announcement
      await running.result;
      this.resultsWithoutTurn.set(running.id, Promise.resolve(INTERRUPTED));
      return;
    }
    const live = this.sessions.liveSessionOf(id);
    if (live !== undefined) {
      await live.stopWithinLimit(async () => {
        // Pi's abort leaves its queues for the next run: emptied first, nothing is read after the stop.
        await live.inEventOrder(() => this.emptyPiQueue(live));
        await live.abortTurn();
      });
    }
    await running.result;
  }

  async pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    await this.sessions.getSession(id);
    return this.listOf(id);
  }

  async takeBackPending(id: SessionId, messageId: string): Promise<UserContent[]> {
    await this.sessions.getSession(id);
    const message = this.heldMessage(id, messageId);
    this.release(id, [message]);
    this.settleWithoutTurn(id, message, Promise.resolve(INTERRUPTED));
    this.announcePending(id);
    const images = message.prompt.images.map(
      ({ mimeType, data }): UserContent => ({ type: "image", mimeType, data: new Uint8Array(Buffer.from(data, "base64")) }),
    );
    return [{ type: "text", text: message.pending.text }, ...images];
  }

  async steerPending(id: SessionId, messageId: string): Promise<void> {
    await this.sessions.getSession(id);
    const message = this.heldMessage(id, messageId);
    if (message.pending.delivery === "steer") return;
    // A follow-up is held only behind a turn; between two of them its own is about to start.
    const running = this.sessions.runningTurnOf(id);
    if (running === undefined) throw alreadyTaken(messageId);
    message.pending = { ...message.pending, delivery: "steer" };
    this.settleWithoutTurn(id, message, running.result);
    this.announcePending(id);
  }

  private queue(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    const isTurnAhead = this.sessions.runningTurnOf(id) !== undefined || this.pendingOf(id).held.length > 0;
    if (!isTurnAhead) return this.sessions.runTurn(id, newTurnKey(), prompt);
    return Promise.resolve(encodeTurnId(id, this.hold(id, "queue", prompt).key));
  }

  private steer(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    const running = this.sessions.runningTurnOf(id);
    if (running === undefined) return this.queue(id, prompt);
    this.hold(id, "steer", prompt);
    return Promise.resolve(running.id);
  }

  private hold(id: SessionId, delivery: PendingMessage["delivery"], prompt: TurnPrompt): HeldMessage {
    const message = {
      key: newTurnKey(),
      prompt,
      pending: newPending(delivery, prompt),
      result: Promise.withResolvers<TurnResult>(),
      trace: currentTrace(),
    };
    this.pendingOf(id).held.push(message);
    this.announcePending(id);
    return message;
  }

  private async takePiEvent(live: LiveSession, event: PiRecord): Promise<void> {
    if (isSteerOpening(event)) {
      if (await this.keepsSteerOpening(live, event)) return;
      await this.answerSteerOpening(live, String(event.id), { action: "continue" });
    } else if (event.type === "queue_update") this.takeQueueUpdate(live.id, event);
  }

  /** `keeps` resolves true for an opening it takes over and later answers through `answerSteerOpening`. */
  interceptSteerOpenings(keeps: (live: LiveSession, event: PiRecord) => Promise<boolean>): void {
    this.keepsSteerOpening = keeps;
  }

  /** Lets Pi go on from a steer opening with the held steers, or has it end the turn there. */
  async answerSteerOpening(live: LiveSession, piRequestId: string, decision: StepDecision): Promise<void> {
    if (decision.action === "continue") {
      const running = this.sessions.runningTurnOf(live.id);
      const isMessageTaken = running !== undefined && !running.isInterruptRequested;
      if (decision.message !== undefined && isMessageTaken) this.hold(live.id, "steer", { text: decision.message, images: [] });
      await this.handOverSteers(live);
    }
    const value = decision.action === "stop" ? STEP_STOP_ANSWER : "";
    live.send({ type: "extension_ui_response", id: piRequestId, value });
  }

  /** Whether a message waits for the running turn's next model request: a held steer, or one Pi holds unread. */
  isMessageDue(id: SessionId): boolean {
    const held = this.pendingBySession.get(id)?.held ?? [];
    return nextSteers(held).length > 0 || this.unreadInPiChecks.some((isUnread) => isUnread(id));
  }

  /** Gives Pi, which waits at an opening, the held steers as one prompt: it would read only one message per step. */
  private async handOverSteers(live: LiveSession): Promise<void> {
    const pending = this.pendingOf(live.id);
    const steers = nextSteers(pending.held);
    const running = this.sessions.runningTurnOf(live.id);
    // Behind another unread message a steer would wait a step in Pi's queue, where it cannot be taken back
    const isPiHoldingUnread = pending.handedOver.length > 0 || this.unreadInPiChecks.some((isUnread) => isUnread(live.id));
    if (steers.length === 0 || isPiHoldingUnread || running === undefined || live.activeTurnKey !== running.key) return;
    // Pi keeps its queue on an abort, so a steer given to a run being stopped would keep the turn open: it starts the next one
    if (running.isInterruptRequested) return;
    this.release(live.id, steers);
    pending.handedOver = steers;
    const limit = Promise.withResolvers<void>();
    const timer = setTimeout(() => {
      // Pi is running it: no longer unread, and later steers need not wait for it
      if (pending.handedOver === steers) this.forgetHandedOver(live.id);
      limit.resolve();
    }, STEER_TAKE_LIMIT_MS);
    await Promise.race([this.giveSteers(live, running, steers), limit.promise]);
    clearTimeout(timer);
  }

  private async giveSteers(live: LiveSession, running: RunningTurn, steers: HeldMessage[]): Promise<void> {
    const command = { ...piPromptCommand(mergedPrompt(steers)), streamingBehavior: "steer" };
    // Pi may answer after the limit, when others are handed over
    const forget = () => {
      if (this.pendingOf(live.id).handedOver === steers) this.forgetHandedOver(live.id);
    };
    try {
      const { disposition } = await live.request<{ disposition?: PromptDisposition }>(command);
      if (disposition !== "queued") forget();
      if (running.isInterruptRequested) await this.stopLateSteers(live, running, steers, disposition);
    } catch (error) {
      forget();
      this.noticeNotReceived(live.id, running.id, steers, reasonOf(error));
    }
  }

  /** Tells the user, in the session, that `messages` are lost, so they can be sent again. */
  private noticeNotReceived(id: SessionId, turn: TurnId, messages: readonly HeldMessage[], reason: string): void {
    const text = messages.map(({ pending }) => pending.text).join(" ");
    this.sessions.addNotice(id, turn, "error", `The agent did not get your message "${text}": ${reason}`);
  }

  /** Stops `steers`, which Pi took only after their turn `stopped` was interrupted. */
  private async stopLateSteers(
    live: LiveSession,
    stopped: RunningTurn,
    steers: readonly HeldMessage[],
    disposition: PromptDisposition | undefined,
  ): Promise<void> {
    if (disposition === "queued") await this.dropLateSteers(live, stopped, steers);
    if (disposition === "started") await live.request({ type: "abort" });
  }

  /** Empties Pi's queue of `lateSteers` and tells the user; the steers of a later turn dropped with them are held again. */
  private async dropLateSteers(live: LiveSession, stopped: RunningTurn, lateSteers: readonly HeldMessage[]): Promise<void> {
    const pending = this.pendingOf(live.id);
    const laterSteers = pending.handedOver;
    const { steering: droppedTexts } = await this.emptyPiQueue(live);
    // Only what Pi dropped: a steer it has read, or still prepares, would reach the agent twice. Each hand-over is one
    // text; Pi may have expanded it or an extension rewritten it, so a second one counts whatever it says
    const isLaterText = droppedTexts.includes(mergedPrompt(laterSteers).text);
    const isLaterDropped = laterSteers.length > 0 && (isLaterText || droppedTexts.length > 1);
    const isLateDropped = droppedTexts.length > (isLaterDropped ? 1 : 0);
    if (isLateDropped) this.noticeNotReceived(live.id, stopped.id, lateSteers, "the turn was stopped before the agent read it");
    const isInterruptedSince = this.pendingBySession.get(live.id) !== pending;
    if (!isLaterDropped || isInterruptedSince) return;
    pending.handedOver = [];
    pending.held.unshift(...laterSteers);
    this.announcePending(live.id);
    if (this.sessions.runningTurnOf(live.id) === undefined) this.startNextHeld(live.id);
  }

  private takeQueueUpdate(id: SessionId, event: PiRecord): void {
    const isRead = !Array.isArray(event.steering) || event.steering.length === 0;
    if (isRead) this.forgetHandedOver(id);
  }

  private forgetHandedOver(id: SessionId): void {
    const pending = this.pendingOf(id);
    if (pending.handedOver.length === 0) return;
    pending.handedOver = [];
    this.announcePending(id);
  }

  /** Starts the next turn with the steers the ended one left unread, else with the oldest follow-up. */
  private startNextHeld(id: SessionId): void {
    this.forgetHandedOver(id);
    const held = this.pendingBySession.get(id)?.held ?? [];
    const steers = nextSteers(held);
    const starting = steers.length > 0 ? steers : held.slice(0, 1);
    const first = starting[0];
    if (first === undefined) return;
    this.release(id, starting);
    this.announcePending(id);
    // A follow-up steered into the turn that ended now has a turn after all.
    const turn = encodeTurnId(id, first.key);
    this.resultsWithoutTurn.delete(turn);
    const started = runWithTrace(first.trace, () => this.sessions.runTurn(id, first.key, mergedPrompt(starting)));
    const running = this.sessions.runningTurnOf(id);
    if (running?.key === first.key) void running.result.then(first.result.resolve);
    started.catch((error: unknown) => {
      const reason = reasonOf(error);
      for (const message of starting) this.noticeNotReceived(id, turn, [message], reason);
      first.result.resolve({ status: "failed", reason: "error", message: reason });
    });
  }

  /** Drops every pending message of `id`; the turn of a dropped follow-up reads `interrupted`. */
  dropPendingMessages(id: SessionId): void {
    const pending = this.pendingBySession.get(id);
    if (pending === undefined || this.listOf(id).length === 0) return;
    for (const message of pending.held) {
      if (message.pending.delivery === "queue") this.settleWithoutTurn(id, message, Promise.resolve(INTERRUPTED));
    }
    this.pendingBySession.delete(id);
    this.announcePending(id);
  }

  /** Whoever awaits the turn of `message`, which never starts, gets `result`. */
  private settleWithoutTurn(id: SessionId, message: HeldMessage, result: Promise<TurnResult>): void {
    this.resultsWithoutTurn.set(encodeTurnId(id, message.key), result);
    message.result.resolve(result);
  }

  /** Keeps a session's steers held while `isUnread` says that Pi has another message to read first. */
  holdSteersWhile(isUnread: (id: SessionId) => boolean): void {
    this.unreadInPiChecks.push(isUnread);
  }

  /** Calls `listener` right before Pi drops the custom messages it has not read. */
  onDroppingUnreadCustomMessages(listener: (id: SessionId) => void): void {
    this.droppingCustomMessagesListeners.push(listener);
  }

  private async emptyPiQueue(live: LiveSession): Promise<ClearedQueue> {
    for (const listener of this.droppingCustomMessagesListeners) listener(live.id);
    return live.request<ClearedQueue>({ type: "clear_queue" });
  }

  private heldMessage(id: SessionId, messageId: string): HeldMessage {
    const isNamed = (message: HeldMessage) => message.pending.id === messageId;
    const pending = this.pendingOf(id);
    const held = pending.held.find(isNamed);
    if (held !== undefined) return held;
    if (pending.handedOver.some(isNamed)) throw alreadyTaken(messageId);
    throw new EngineError("not_found", `No pending message ${messageId} in session ${id}`);
  }

  private release(id: SessionId, released: readonly HeldMessage[]): void {
    const pending = this.pendingOf(id);
    pending.held = pending.held.filter((message) => !released.includes(message));
  }

  private pendingOf(id: SessionId): SessionPending {
    const known = this.pendingBySession.get(id);
    if (known !== undefined) return known;
    const created: SessionPending = { held: [], handedOver: [] };
    this.pendingBySession.set(id, created);
    return created;
  }

  private listOf(id: SessionId): PendingMessage[] {
    const pending = this.pendingBySession.get(id);
    return pending === undefined ? [] : [...pending.handedOver, ...pending.held].map((message) => message.pending);
  }

  announcePending(id: SessionId): void {
    this.api.appendEvent({ type: "pending.updated", session: id, at: new Date().toISOString(), pending: this.listOf(id) });
  }
}

/** Whether `event` asks for the held steers, and is no dialog for the user. */
export function isSteerOpening(event: PiRecord): boolean {
  return event.type === "extension_ui_request" && event.method === "input" && event.title === STEER_OPENING_TITLE;
}

/** The steers the agent takes next: the oldest, with those after it up to one Pi must read by itself. */
function nextSteers(held: readonly HeldMessage[]): HeldMessage[] {
  const steers = held.filter((message) => message.pending.delivery === "steer");
  const firstAlone = steers.findIndex(isReadAlone);
  if (firstAlone === -1) return steers;
  return steers.slice(0, Math.max(1, firstAlone));
}

/** A `/` command or skill block counts only at a prompt's start, an output request only at its end. */
function isReadAlone({ prompt, pending }: HeldMessage): boolean {
  return prompt.text.startsWith("/") || prompt.text.startsWith("<skill ") || prompt.text !== pending.text;
}

function mergedPrompt(messages: readonly HeldMessage[]): TurnPrompt {
  const texts = messages.map(({ prompt }) => prompt.text).filter((text) => text !== "");
  return { text: texts.join("\n\n"), images: messages.flatMap(({ prompt }) => prompt.images) };
}

function reasonOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function alreadyTaken(messageId: string): EngineError {
  return new EngineError("conflict", `The agent is already taking message ${messageId}`);
}

function summedUsage(results: readonly (TurnResult | undefined)[]): TurnUsage {
  const sum: TurnUsage = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };
  for (const result of results) {
    if (result?.status !== "completed" || result.usage === null) continue;
    const { inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, costUsd } = result.usage;
    sum.inputTokens += inputTokens;
    sum.outputTokens += outputTokens;
    sum.cacheReadTokens += cacheReadTokens;
    sum.cacheWriteTokens += cacheWriteTokens;
    if (costUsd !== null) sum.costUsd = (sum.costUsd ?? 0) + costUsd;
  }
  return sum;
}

function newPending(delivery: PendingMessage["delivery"], prompt: TurnPrompt): PendingMessage {
  const { text } = splitOutputRequest(prompt.text);
  return { id: crypto.randomUUID(), delivery, text, at: new Date().toISOString() };
}
