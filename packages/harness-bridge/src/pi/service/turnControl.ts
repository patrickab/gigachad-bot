// The Pi service's turn control: `send` with every delivery, `awaitTurn`, `sessionUsage`, `interrupt`,
// `pendingMessages` and the `pending.updated` events (capabilities `steer` and `queue`).
// - Queue: a follow-up sent while a turn runs is held here, never in Pi's follow-up queue, with the turn key chosen
//   when it is queued; when the turn before it ends (`Sessions.onTurnEnded`) the oldest one starts as a turn of its
//   own, behind its own turn marker. On an idle session it starts at once, as `send` does
// - Steer: sent to Pi as a prompt with `streamingBehavior: "steer"` between two of Pi's events
//   (`LiveSession.inEventOrder`), so it never races the check that ends the turn; Pi reads it as a `user` message of
//   the running turn, which the engine's extension marks as a steer. It is pending until Pi's `queue_update` no
//   longer lists it (Pi reads steers oldest first). A turn that ended before the steer got through: the steer runs as
//   a turn of its own, as on an idle session
// - Interrupt: drops every pending message (a dropped follow-up's turn awaits `interrupted`), announces the empty
//   list, has Pi drop its own queue (`clear_queue`), then aborts; so no turn starts and no steer is read after the
//   stop, and `pendingMessages` is what the agent will still read: nothing. A follow-up that is starting is stopped
//   too: cancelled before it reaches Pi (`Sessions.cancelTurnStart`), or aborted once Pi accepted its prompt. A
//   cancelled turn awaits `interrupted` from here only once it ended, so after the session's announcement. The turn
//   is marked `isInterruptRequested` first, so injected context stays out of a run being stopped
// - The pending list lives in the service's memory: a service restart forgets held follow-ups
// - Output schema: appended to the prompt's text as the request `../structuredOutput.ts` writes, so it reaches the
//   agent and the session file; a pending message shows the text without it
// - `sessionUsage` builds the conversation once for all turns. The running turn is left out by its key: between two
//   steps its messages read as a completed turn
// - `dropPendingMessages` is the interrupt's drop, open to other groups (crash recovery, `onRunEnd`'s stop)
// - `onDroppingUnreadCustomMessages`: a group whose custom messages Pi holds unread (injected context) hears of an
//   interrupt right before its `clear_queue` drops them, so it can deliver them again once the turn ended
// The operation group of turn control, listed in `sessionMethods.ts`, which creates the one `TurnControl` every group
// gets; builds on `sessions.ts` (turns, live sessions) and `liveSession.ts` (Pi events, prompts).
import type { JsonSchema, PendingMessage, SessionId, TurnId, TurnResult, TurnUsage, UserContent } from "harness-bridge";

import { decodeTurnId, encodeTurnId, newTurnKey } from "../ids";
import type { PiRecord } from "../piProcess";
import { outputRequestPrompt, splitOutputRequest } from "../structuredOutput";
import type { PiImageBlock } from "../sessionFile";
import { piPromptCommand, type LiveSession, type TurnPrompt } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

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

const INTERRUPTED: TurnResult = { status: "interrupted" };

/** A follow-up held until the turn before it ended. */
type HeldTurn = {
  key: string;
  prompt: TurnPrompt;
  pending: PendingMessage;
  result: ReturnType<typeof Promise.withResolvers<TurnResult>>;
};

/** What one session has pending: every unread message in send order, and the held follow-ups among them. */
type SessionPending = { messages: PendingMessage[]; followUps: HeldTurn[] };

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
  private readonly pendingBySession = new Map<SessionId, SessionPending>();
  /** Follow-ups dropped before their turn started: they await as interrupted. */
  private readonly droppedTurns = new Set<TurnId>();
  private readonly droppingCustomMessagesListeners: ((id: SessionId) => void)[] = [];

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
  ) {
    sessions.onTurnEnded((id) => this.startNextFollowUp(id));
    sessions.onSessionDeleted((id) => {
      this.pendingBySession.delete(id);
      for (const turn of this.droppedTurns) if (decodeTurnId(turn).session === id) this.droppedTurns.delete(turn);
    });
    sessions.onLiveSessionStarted((live) => live.observe((event) => this.takePiEvent(live.id, event)));
    api.addBusyCheck(() => [...this.pendingBySession.values()].some((pending) => pending.followUps.length > 0));
  }

  async send(id: SessionId, prompt: TurnPrompt, delivery: Delivery): Promise<TurnId> {
    if (delivery === "send") return this.sessions.send(id, prompt);
    await this.sessions.getSession(id);
    return delivery === "steer" ? this.steer(id, prompt) : this.queue(id, prompt);
  }

  awaitTurn(turn: TurnId): Promise<TurnResult> {
    if (this.droppedTurns.has(turn)) return Promise.resolve(INTERRUPTED);
    const { session, key } = decodeTurnId(turn);
    const held = this.pendingBySession.get(session)?.followUps.find((followUp) => followUp.key === key);
    return held?.result.promise ?? this.sessions.awaitTurn(turn);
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
    await this.sessions.getSession(id);
    const running = this.sessions.runningTurnOf(id);
    this.dropPendingMessages(id);
    if (running === undefined) return;
    running.isInterruptRequested = true;
    if (this.sessions.cancelTurnStart(id)) {
      // A turn still starting ends before its marker, so no file entry ever names it. Recorded once it ended, so
      // its waiters hear of the end after the session's announcement, as running turns' waiters do.
      await running.result;
      this.droppedTurns.add(running.id);
      return;
    }
    const live = this.sessions.liveSessionOf(id);
    if (live !== undefined) {
      await live.inEventOrder(async () => {
        await this.keepUnreadCustomMessages(live);
        // Pi's abort leaves its queues for the next run: emptied first, nothing is read after the stop.
        await live.request({ type: "clear_queue" });
      });
      await live.abortTurn();
    }
    await running.result;
  }

  async pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    await this.sessions.getSession(id);
    return [...(this.pendingBySession.get(id)?.messages ?? [])];
  }

  /** Queues a follow-up behind the running turn, or starts it at once on an idle session. */
  private queue(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    const pending = this.pendingOf(id);
    const isTurnAhead = this.sessions.runningTurnOf(id) !== undefined || pending.followUps.length > 0;
    if (!isTurnAhead) return this.sessions.runTurn(id, newTurnKey(), prompt);
    const held: HeldTurn = {
      key: newTurnKey(),
      prompt,
      pending: newPending("queue", prompt),
      result: Promise.withResolvers(),
    };
    pending.followUps.push(held);
    pending.messages.push(held.pending);
    this.announcePending(id);
    return Promise.resolve(encodeTurnId(id, held.key));
  }

  private async steer(id: SessionId, prompt: TurnPrompt): Promise<TurnId> {
    const running = this.sessions.runningTurnOf(id);
    const live = this.sessions.liveSessionOf(id);
    if (running === undefined || live === undefined) return this.queue(id, prompt);
    const isSent = await live.inEventOrder(async () => {
      if (live.activeTurnKey !== running.key) return false;
      await this.sendSteer(live, prompt);
      return true;
    });
    return isSent ? running.id : this.queue(id, prompt);
  }

  /** Pending until Pi reads it; Pi answers `started` instead of `queued` when it was between two runs of the turn. */
  private async sendSteer(live: LiveSession, prompt: TurnPrompt): Promise<void> {
    const steer = newPending("steer", prompt);
    this.pendingOf(live.id).messages.push(steer);
    this.announcePending(live.id);
    let disposition: string | undefined;
    try {
      ({ disposition } = await live.request<{ disposition?: string }>({
        ...piPromptCommand(prompt),
        streamingBehavior: "steer",
      }));
    } finally {
      if (disposition !== "queued") this.removePending(live.id, [steer]);
    }
  }

  /** Pi's `queue_update` lists the steers still unread: the ones before them were read. */
  private takePiEvent(id: SessionId, event: PiRecord): void {
    if (event.type !== "queue_update") return;
    const unreadCount = Array.isArray(event.steering) ? event.steering.length : 0;
    const steers = this.pendingOf(id).messages.filter((message) => message.delivery === "steer");
    this.removePending(id, steers.slice(0, Math.max(0, steers.length - unreadCount)));
  }

  /** Called as a turn stops running: the oldest held follow-up starts as the next turn. */
  private startNextFollowUp(id: SessionId): void {
    const next = this.pendingBySession.get(id)?.followUps.shift();
    if (next === undefined) return;
    this.removePending(id, [next.pending]);
    const started = this.sessions.runTurn(id, next.key, next.prompt);
    const running = this.sessions.runningTurnOf(id);
    if (running?.key === next.key) void running.result.then(next.result.resolve);
    started.catch((error: unknown) => {
      const message = error instanceof Error ? error.message : String(error);
      next.result.resolve({ status: "failed", reason: "error", message });
    });
  }

  /** Drops every pending message of `id`: a held follow-up's turn awaits `interrupted`, none of them starts. */
  dropPendingMessages(id: SessionId): void {
    const pending = this.pendingBySession.get(id);
    if (pending === undefined || pending.messages.length === 0) return;
    for (const held of pending.followUps) {
      this.droppedTurns.add(encodeTurnId(id, held.key));
      held.result.resolve(INTERRUPTED);
    }
    pending.followUps.splice(0);
    pending.messages.splice(0);
    this.announcePending(id);
  }

  /** Calls `listener` with the session of every interrupt, right before Pi drops its unread custom messages. */
  onDroppingUnreadCustomMessages(listener: (id: SessionId) => void): void {
    this.droppingCustomMessagesListeners.push(listener);
  }

  /** The interrupt's place for what Pi holds unread besides user messages: `clear_queue` drops it right after. */
  private async keepUnreadCustomMessages(live: LiveSession): Promise<void> {
    for (const listener of this.droppingCustomMessagesListeners) listener(live.id);
  }

  private removePending(id: SessionId, removed: PendingMessage[]): void {
    if (removed.length === 0) return;
    const pending = this.pendingOf(id);
    pending.messages = pending.messages.filter((message) => !removed.includes(message));
    this.announcePending(id);
  }

  private pendingOf(id: SessionId): SessionPending {
    const known = this.pendingBySession.get(id);
    if (known !== undefined) return known;
    const created: SessionPending = { messages: [], followUps: [] };
    this.pendingBySession.set(id, created);
    return created;
  }

  private announcePending(id: SessionId): void {
    const pending = [...this.pendingOf(id).messages];
    this.api.appendEvent({ type: "pending.updated", session: id, at: new Date().toISOString(), pending });
  }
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
