// The Pi service's turn control: `send` with every delivery, `awaitTurn`, `sessionUsage`, `interrupt`,
// `pendingMessages` with `takeBackPending` / `steerPending`, and the `pending.updated` events (capabilities `steer` and
// `queue`).
// - The one queue of a session's unread messages is here, never Pi's: a message stays held, so it can still be taken
//   back or changed, until the moment the agent takes it. The list is `pendingMessages`, in send order
// - Follow-up (`queue`): gets its turn key when it is queued; when the turn before it ends (`Sessions.onTurnEnded`) the
//   oldest one starts as a turn of its own, behind its own turn marker. On an idle session it starts at once, as `send`
// - Held messages whose turn cannot start (the session is open in another Pi) are not held again: their turn ends
//   failed, and an error notice per message keeps its text in the thread
// - Steer: Pi reads steers at one point, between the end of a step (one model answer and its tool calls) and the next
//   model call. Right before it the engine's extension asks for them (`isSteerOpening`) and Pi waits for the answer:
//   the held steers go to Pi as one prompt with `streamingBehavior: "steer"` (`mergedPrompt`), then the ask is
//   answered. Pi's own queue would read one steer per step and lets none be taken back
//   - The ask is answered after `STEER_TAKE_LIMIT_MS` at the latest: a steered `/` command may wait for the user or for
//     Pi to get idle, which Pi cannot while it waits here
//   - Handed over, they stay listed until Pi's `queue_update` shows the prompt read: Pi may compact in between
//   - While Pi holds an unread injected context (`holdSteersWhile`) they stay held: Pi reads one message per step, so
//     they would wait a step in its queue, where none can be taken back. They reach the agent no later this way
//   - A steer Pi must read by itself goes alone, at an opening of its own: a `/` command, a skill block (it is one only
//     at a message's start) or one with an output request
//   - Steers the turn ended without reading (it failed, or they came after its last step) start the next turn, before
//     any follow-up
// - Interrupt: drops every pending message (a dropped follow-up's turn awaits `interrupted`), announces the empty
//   list, has Pi drop its own queue (`clear_queue`), then aborts; so no turn starts and no steer is read after the
//   stop, and `pendingMessages` is what the agent will still read: nothing. A follow-up that is starting is stopped
//   too: cancelled before it reaches Pi (`Sessions.cancelTurnStart`), or aborted once Pi accepted its prompt. A
//   cancelled turn awaits `interrupted` from here only once it ended, so after the session's announcement. The turn
//   is marked `isInterruptRequested` first, so injected context and steers stay out of a run being stopped. A Pi that
//   does not stop the turn in time is ended (`LiveSession.stopWithinLimit`)
//   - Arrival order counts: on a running turn, interrupt, steer and follow-up act without a read before (reads finish
//     in any order), so a message sent after the stop is neither dropped by it nor read in the stopped turn
//   - Trap: Pi may still prepare a steer it was given (an extension's slow `input` handler) when the opening was
//     answered after its limit. It then queues it in the aborted run, which would keep the turn open, or starts a run
//     with it: `stopLateSteers` empties the queue or aborts that run. The queue may hold a later turn's steer by then:
//     one Pi's answer to `clear_queue` lists is held again. Pi lists a text as it queued it, so a steer an extension
//     rewrote or Pi expanded is not recognised
// - The pending list lives in the service's memory: a service restart forgets held follow-ups. After a
//   crash `lifecycle.ts` announces the empty list
// - Output schema: appended to the prompt's text as the request `../structuredOutput.ts` writes, so it reaches the
//   agent and the session file; a pending message shows the text without it
// - `sessionUsage` builds the conversation once for all turns. The running turn is left out by its key: between two
//   steps its messages read as a completed turn
// - `dropPendingMessages` is the interrupt's drop, open to other groups (crash recovery, `onRunEnd`'s stop)
// - `onDroppingUnreadCustomMessages`: a group whose custom messages Pi holds unread (injected context) hears of an
//   interrupt right before its `clear_queue` drops them, so it can deliver them again once the turn ended
// - `stepHooks.ts` takes over an opening of a hooked session (`interceptSteerOpenings`) and answers it later with its
//   decision (`answerSteerOpening`): a message goes in as a steer, `stop` hands no steer over
// The operation group of turn control, listed in `sessionMethods.ts`, which creates the one `TurnControl` every group
// gets; builds on `sessions.ts` (turns, live sessions) and `liveSession.ts` (Pi events, prompts).
import { EngineError, type JsonSchema, type PendingMessage, type SessionId, type StepDecision, type TurnId, type TurnResult, type TurnUsage, type UserContent } from "harness-bridge";

import { decodeTurnId, encodeTurnId, newTurnKey } from "../ids";
import { STEER_OPENING_TITLE, STEP_STOP_ANSWER } from "../piExtension";
import type { PiRecord } from "../piProcess";
import { outputRequestPrompt, splitOutputRequest } from "../structuredOutput";
import type { PiImageBlock } from "../sessionFile";
import { piPromptCommand, type LiveSession, type PromptDisposition, type TurnPrompt } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { RunningTurn, Sessions } from "./sessions";

/**
 * The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
 * outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
 * supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).
 */
export const TURN_CONTROL_METHODS = {
  send: "turns.send",
  awaitTurn: "turns.await",
  sessionUsage: "turns.sessionUsage",
  interrupt: "turns.interrupt",
  pendingMessages: "turns.pending",
  takeBackPending: "turns.takeBackPending",
  steerPending: "turns.steerPending",
} as const;

export type WireImage = Extract<UserContent, { type: "image" }>;

export type Delivery = "send" | "steer" | "queue";

export type SendInput = {
  id: SessionId;
  text: string;
  images: WireImage[];
  delivery?: Delivery;
  outputSchema?: JsonSchema;
};

/** `message`: the id of a pending message. */
export type PendingInput = { id: SessionId; message: string };

/** How long Pi waits at a steer opening for its own answer to the steers it is given. */
const STEER_TAKE_LIMIT_MS = 1_000;

const INTERRUPTED: TurnResult = { status: "interrupted" };

/** A message the agent has not taken yet. */
type HeldMessage = {
  prompt: TurnPrompt;
  pending: PendingMessage;
  /** The key of the turn it starts if it starts one: a follow-up always, a steer when its turn ended without it. */
  key: string;
  result: ReturnType<typeof Promise.withResolvers<TurnResult>>;
};

/** One session's unread messages in send order; `handedOver`: the steers Pi got as one prompt and has not read. */
type SessionPending = { held: HeldMessage[]; handedOver: HeldMessage[] };

/** Pi's answer to `clear_queue`: the user texts it dropped. */
type ClearedQueue = { steering: string[]; followUp: string[] };

const turnControlGroup: OperationGroup = {
  capabilities: ["steer", "queue"],
  methods: Object.values(TURN_CONTROL_METHODS),
  register: ({ service, turnControl }) => {
    service.registerMethod(TURN_CONTROL_METHODS.send, (input: SendInput) =>
      turnControl.send(input.id, promptOf(input), input.delivery ?? "send"),
    );
    service.registerMethod(TURN_CONTROL_METHODS.awaitTurn, (input: { turn: TurnId }) =>
      turnControl.awaitTurn(input.turn),
    );
    service.registerMethod(TURN_CONTROL_METHODS.sessionUsage, (input: { id: SessionId }) =>
      turnControl.sessionUsage(input.id),
    );
    service.registerMethod(TURN_CONTROL_METHODS.interrupt, (input: { id: SessionId }) =>
      turnControl.interrupt(input.id),
    );
    service.registerMethod(TURN_CONTROL_METHODS.pendingMessages, (input: { id: SessionId }) =>
      turnControl.pendingMessages(input.id),
    );
    service.registerMethod(TURN_CONTROL_METHODS.takeBackPending, (input: PendingInput) =>
      turnControl.takeBackPending(input.id, input.message),
    );
    service.registerMethod(TURN_CONTROL_METHODS.steerPending, (input: PendingInput) =>
      turnControl.steerPending(input.id, input.message),
    );
  },
};

export default turnControlGroup;

/** The images go inline, an output schema as the request appended to the text. */
function promptOf(input: SendInput): TurnPrompt {
  const text = input.outputSchema === undefined ? input.text : outputRequestPrompt(input.text, input.outputSchema);
  return { text, images: piImagesOf(input.images) };
}

/** Pi takes images as base64. */
export function piImagesOf(images: WireImage[]): PiImageBlock[] {
  return images.map(({ mimeType, data }) => ({ type: "image", mimeType, data: Buffer.from(data).toString("base64") }));
}

export class TurnControl {
  /** Answers `true` for an opening it keeps, to answer it later through `answerSteerOpening`. */
  private keepsSteerOpening: (live: LiveSession, event: PiRecord) => Promise<boolean> = async () => false;
  private readonly pendingBySession = new Map<SessionId, SessionPending>();
  /** What the turns of follow-ups that never started one await: `interrupted`, or the turn they were steered into. */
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
      // A turn still starting ends before its marker, so no file entry ever names it. Recorded once it ended, so
      // its waiters hear of the end after the session's announcement, as running turns' waiters do.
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

  /** Holds a follow-up behind the running turn, or starts it at once on an idle session. */
  private queue(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    const isTurnAhead = this.sessions.runningTurnOf(id) !== undefined || this.pendingOf(id).held.length > 0;
    if (!isTurnAhead) return this.sessions.runTurn(id, newTurnKey(), prompt);
    return Promise.resolve(encodeTurnId(id, this.hold(id, "queue", prompt).key));
  }

  /** Holds a steer until the running turn's next opening; on an idle session it starts a turn. */
  private steer(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    const running = this.sessions.runningTurnOf(id);
    if (running === undefined) return this.queue(id, prompt);
    this.hold(id, "steer", prompt);
    return Promise.resolve(running.id);
  }

  private hold(id: SessionId, delivery: PendingMessage["delivery"], prompt: TurnPrompt): HeldMessage {
    const message = { key: newTurnKey(), prompt, pending: newPending(delivery, prompt), result: Promise.withResolvers<TurnResult>() };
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

  interceptSteerOpenings(keeps: (live: LiveSession, event: PiRecord) => Promise<boolean>): void {
    this.keepsSteerOpening = keeps;
  }

  /** Lets Pi go on from a steer opening, the held steers queued in it first, or has it end the turn there. */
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

  /** Gives Pi, which waits for it, the steers held so far as one prompt; Pi reads it before its next model call. */
  private async handOverSteers(live: LiveSession): Promise<void> {
    const pending = this.pendingOf(live.id);
    const steers = nextSteers(pending.held);
    const running = this.sessions.runningTurnOf(live.id);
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
      if (running.isInterruptRequested) await this.stopLateSteers(live, disposition);
    } catch (error) {
      forget();
      this.noticeNotReceived(live.id, running.id, steers.map((steer) => steer.pending.text).join(" "), reasonOf(error));
    }
  }

  /** Tells the user, in the session, that the message `text` is lost, so it can be sent again. */
  private noticeNotReceived(id: SessionId, turn: TurnId, text: string, reason: string): void {
    this.sessions.addNotice(id, turn, "error", `The agent did not get your message "${text}": ${reason}`);
  }

  /** Takes back from Pi the steers it took, as `disposition` says, only after their turn was interrupted. */
  private async stopLateSteers(live: LiveSession, disposition: PromptDisposition | undefined): Promise<void> {
    if (disposition === "queued") await this.dropLateSteers(live);
    if (disposition === "started") await live.request({ type: "abort" });
  }

  /** Empties Pi's queue of late steers; the steers of a later turn dropped with them are held again. */
  private async dropLateSteers(live: LiveSession): Promise<void> {
    const pending = this.pendingOf(live.id);
    const laterSteers = pending.handedOver;
    const { steering: droppedTexts } = await this.emptyPiQueue(live);
    // Only what Pi dropped: a steer it has read, or still prepares, would reach the agent twice
    const isLaterDropped = laterSteers.length > 0 && droppedTexts.includes(mergedPrompt(laterSteers).text);
    const isInterruptedSince = this.pendingBySession.get(live.id) !== pending;
    if (!isLaterDropped || isInterruptedSince) return;
    pending.handedOver = [];
    pending.held.unshift(...laterSteers);
    this.announcePending(live.id);
    if (this.sessions.runningTurnOf(live.id) === undefined) this.startNextHeld(live.id);
  }

  /** Pi lists its unread steers after every change: none left means it read the ones handed over. */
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

  /** Called as a turn stops running: the steers it left unread start the next turn, else the oldest follow-up does. */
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
    const started = this.sessions.runTurn(id, first.key, mergedPrompt(starting));
    const running = this.sessions.runningTurnOf(id);
    if (running?.key === first.key) void running.result.then(first.result.resolve);
    started.catch((error: unknown) => {
      const reason = reasonOf(error);
      for (const { pending } of starting) this.noticeNotReceived(id, turn, pending.text, reason);
      first.result.resolve({ status: "failed", reason: "error", message: reason });
    });
  }

  /** Drops every pending message of `id`: a held follow-up's turn awaits `interrupted`, none of them starts. */
  dropPendingMessages(id: SessionId): void {
    const pending = this.pendingBySession.get(id);
    if (pending === undefined || this.listOf(id).length === 0) return;
    for (const message of pending.held) {
      if (message.pending.delivery === "queue") this.settleWithoutTurn(id, message, Promise.resolve(INTERRUPTED));
    }
    this.pendingBySession.delete(id);
    this.announcePending(id);
  }

  /** The turn `message` was promised never starts: whoever awaits it, now or later, gets `result`. */
  private settleWithoutTurn(id: SessionId, message: HeldMessage, result: Promise<TurnResult>): void {
    this.resultsWithoutTurn.set(encodeTurnId(id, message.key), result);
    message.result.resolve(result);
  }

  /** Keeps a session's steers held while `isUnread`: Pi has a message of another group it reads first. */
  holdSteersWhile(isUnread: (id: SessionId) => boolean): void {
    this.unreadInPiChecks.push(isUnread);
  }

  /** Calls `listener` with the session of every interrupt, right before Pi drops its unread custom messages. */
  onDroppingUnreadCustomMessages(listener: (id: SessionId) => void): void {
    this.droppingCustomMessagesListeners.push(listener);
  }

  /** Drops all Pi holds unread and answers the user texts among it; the owners of custom messages are told first. */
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

  /** Announces the pending list as it is; open to crash recovery, whose service starts with an empty one. */
  announcePending(id: SessionId): void {
    this.api.appendEvent({ type: "pending.updated", session: id, at: new Date().toISOString(), pending: this.listOf(id) });
  }
}

/** Whether `event` is the engine's extension asking for the held steers, not a dialog for the user. */
export function isSteerOpening(event: PiRecord): boolean {
  return event.type === "extension_ui_request" && event.method === "input" && event.title === STEER_OPENING_TITLE;
}

/** The steers of `held` the agent takes next: the oldest, with those after it up to one Pi must read by itself. */
function nextSteers(held: readonly HeldMessage[]): HeldMessage[] {
  const steers = held.filter((message) => message.pending.delivery === "steer");
  const firstAlone = steers.findIndex(isReadAlone);
  if (firstAlone === -1) return steers;
  return steers.slice(0, Math.max(1, firstAlone));
}

/** A `/` command or skill block counts only at a prompt's start, an output request (which the pending text lacks) only at its end. */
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

/** The pending message of `prompt`: the text the consumer sent, without an output request. */
function newPending(delivery: PendingMessage["delivery"], prompt: TurnPrompt): PendingMessage {
  const { text } = splitOutputRequest(prompt.text);
  return { id: crypto.randomUUID(), delivery, text, at: new Date().toISOString() };
}
