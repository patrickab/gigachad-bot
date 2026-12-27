// Operation group of keyed messages: `sendOnce` sends a message at most once per key, `sentTurn` answers the turn that
// holds it.
// - The session file is the only record: the turn marker carries the key, and the message counts as sent once what the
//   marker opened follows it on the active branch. So a key is free again after a rewind past its message, and a marker
//   left by a Pi that died before it stored the message holds nothing
// - A call rejects only when its message is under way no more, so the next call with the key may start anew
import { EngineError, type SendOnceResult, type SessionId, type TurnId } from "harness-bridge";

import { isPlainObject } from "../../values";
import { encodeTurnId, newTurnKey } from "../ids";
import { activeBranch, type PiEntry, type PiMessage } from "../sessionFile";
import { TURN_HANDLED_TYPE, TURN_MARKER_TYPE } from "../transcriptItems";
import { OPERATIONS, SEND_ONCE_METHODS } from "../wire/operations";
import type { LiveSession, TurnPrompt } from "./liveSession";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { piImagesOf } from "./turnControl";

const sendOnceGroup: OperationGroup = {
  ...OPERATIONS.sendOnce,
  register: ({ service, sessions }) => {
    const keyedMessages = new KeyedMessages(sessions);
    service.registerMethod(SEND_ONCE_METHODS.sendOnce, ({ id, text, images, key }) =>
      keyedMessages.sendOnce(id, { text, images: piImagesOf(images) }, key),
    );
    service.registerMethod(SEND_ONCE_METHODS.sentTurn, ({ id, key }) => keyedMessages.sentTurn(id, key));
  },
};

export default sendOnceGroup;

class KeyedMessages {
  /** The first calls under way, by session and key: a call with the same key is their repeat. */
  private readonly underWay = new Map<string, Promise<SendOnceResult>>();
  /** Called at the first user message of the turn with the key, for the turns whose message is not stored yet. */
  private readonly messageListeners = new Map<string, () => void>();

  constructor(private readonly sessions: Sessions) {
    sessions.onLiveSessionStarted((live) =>
      live.observe((event) => {
        const isUserMessage = event.type === "message_end" && (event.message as PiMessage).role === "user";
        if (isUserMessage && live.activeTurnKey !== null) this.messageListeners.get(live.activeTurnKey)?.();
      }),
    );
  }

  async sendOnce(id: SessionId, prompt: TurnPrompt, key: string): Promise<SendOnceResult> {
    requireKey(key);
    const callKey = JSON.stringify([id, key]);
    const firstCall = this.underWay.get(callKey);
    if (firstCall !== undefined) return { turn: (await firstCall).turn, isRepeat: true };
    const sent = this.sendUnlessHeld(id, prompt, key).finally(() => this.underWay.delete(callKey));
    this.underWay.set(callKey, sent);
    return sent;
  }

  async sentTurn(id: SessionId, key: string): Promise<TurnId | null> {
    requireKey(key);
    const { file } = await this.sessions.sessionOnDisk(id);
    const { entries } = await this.sessions.sessionFiles.read(file);
    const turnKey = turnKeyOfMessage(activeBranch(entries), key);
    return turnKey === undefined ? null : encodeTurnId(id, turnKey);
  }

  private async sendUnlessHeld(id: SessionId, prompt: TurnPrompt, key: string): Promise<SendOnceResult> {
    const heldTurn = await this.sentTurn(id, key);
    if (heldTurn !== null) return { turn: heldTurn, isRepeat: true };
    const startedTurn = await this.startTurn(id, { ...prompt, messageKey: key });
    const storedTurn = await this.sentTurn(id, key);
    if (storedTurn === null) {
      throw new EngineError("unavailable", `Pi did not store the message in session ${id}; repeat the call`);
    }
    return { turn: storedTurn, isRepeat: storedTurn !== startedTurn };
  }

  /** Starts a turn of `prompt`; answers once its message is stored, or the turn ended without one. */
  private async startTurn(id: SessionId, prompt: TurnPrompt & { messageKey: string }): Promise<TurnId> {
    const turnKey = newTurnKey();
    const messageEnded = Promise.withResolvers<void>();
    this.messageListeners.set(turnKey, messageEnded.resolve);
    try {
      // Asked again under the writer lock: a Pi left behind by a killed service may have stored the message meanwhile
      const isStillWanted = async () => (await this.sentTurn(id, prompt.messageKey)) === null;
      const accepted = this.sessions.runTurn(id, turnKey, prompt, isStillWanted);
      // Recorded in the synchronous step of `runTurn`; of another turn when that refused, which `accepted` tells
      const running = this.sessions.runningTurnOf(id);
      const turn = await accepted;
      await Promise.race([messageEnded.promise, running?.result]);
      await untilAppended(this.sessions.liveSessionOf(id));
      return turn;
    } finally {
      this.messageListeners.delete(turnKey);
    }
  }
}

/** Pi emits a message right before it appends it: an answer to a later request proves the append. */
async function untilAppended(live: LiveSession | undefined): Promise<void> {
  // A Pi that is gone appends nothing more
  await live?.request({ type: "get_state" }).catch(() => undefined);
}

function requireKey(key: string): void {
  if (typeof key !== "string" || key === "") {
    throw new EngineError("invalid_input", "The key of a message must be a non-empty text");
  }
}

/** The key of the turn that the message with `messageKey` opened on `branch`, `undefined` when the branch lacks it. */
function turnKeyOfMessage(branch: readonly PiEntry[], messageKey: string): string | undefined {
  const markerIndex = branch.findLastIndex((entry) => markerDataOf(entry)?.messageKey === messageKey);
  if (markerIndex === -1) return undefined;
  const opened = branch.slice(markerIndex + 1).find((entry) => markerDataOf(entry) !== undefined || isTakenMessage(entry));
  if (opened === undefined || !isTakenMessage(opened)) return undefined;
  return markerDataOf(branch[markerIndex]!)?.turn as string;
}

function markerDataOf(entry: PiEntry): Record<string, unknown> | undefined {
  const isMarker = entry.type === "custom" && entry.customType === TURN_MARKER_TYPE;
  return isMarker && isPlainObject(entry.data) ? entry.data : undefined;
}

/** A user message, or the record that Pi handled one without storing it (an extension command). */
function isTakenMessage(entry: PiEntry): boolean {
  if (entry.type === "message") return entry.message.role === "user";
  return entry.type === "custom" && entry.customType === TURN_HANDLED_TYPE;
}
