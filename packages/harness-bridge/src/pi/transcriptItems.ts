// The one mapping of a Pi conversation to turns and transcript items, shared by the stored path (a session file's
// active branch, `readConversation`) and the live path (the service feeding the messages Pi streams to a
// `Conversation`). Pure: no process, no socket, no clock; every `at` is an input.
// - Feed order is branch order. A turn marker (`custom` entry `harness-bridge.turn`) starts the turn of its key and
//   takes the first user message after it while that turn holds no message yet; a user message a steer mark
//   (`harness-bridge.steer`, matched by the user message's `timestamp`, whether the mark lies before or after it)
//   names belongs to the turn in progress; any other user message starts a turn keyed by its own entry id (a terminal
//   Pi's). Every other message belongs to the turn in progress, an injected context to the turn its `details.turn`
//   names. A message before any turn gives no item, except where a terminal Pi's conversation has no user message to
//   start with (a skill opened it): the first assistant message opens a turn, together with the displayed custom
//   message before it, keyed by the earlier one's entry id
// - Ids (`ids.ts`): a message's position counts the user, assistant, toolResult and custom messages of its turn, so
//   live and stored items are equal when both feed the same messages in the same order. Pi's `system` and
//   `bashExecution` messages and other entries give no item and take no position
// - Nested calls (calls a tool made while it ran, e.g. a codemode script's): read from the `nestedCalls` record of the
//   calling call's tool result message, live and stored alike, as a `tool_call` item and, unless `unfinished`, a
//   `tool_result` item (empty output, or the kept error text) each with `parentCallId`, placed before that message's
//   `tool_result` item. They take no position: their ids name the nested call (`ids.ts`)
// - A tool result's `images` are its content's, then its details' `nestedImages`: images of nested calls that the tool
//   did not return
// - A tool result's `diff` and `card` are its details' `patch` and `card`, its other details are dropped; a `card` of
//   `null` counts as none
// - `at` = the given time: the message's own `timestamp` for user, assistant and toolResult messages; for a custom
//   message the time of its `custom_message` entry (Pi stamps the entry anew when it appends it, so the live path
//   passes the stored entry's time, never the streamed message's)
// - Custom messages: `harness-bridge.injected-context` gives a `context_injected` item from its details; folds and
//   prunes give the items `contextEdits.ts` gives, none when a record does not resolve; any other kind gives a `native`
//   item `custom/<customType>` with the message's `content`, `details` and `display` when Pi displays it, else none
// - A turn's result is a function of its messages: its last assistant message ends it unless a tool call is still
//   due (`toolUse`, or a tool result or steer came after); `undefined` while it has no end, which the service reads as
//   running, or as `TURN_LEFT_WITHOUT_END` when no process runs it. A turn-handled record (`TURN_HANDLED_TYPE`: Pi
//   handled the turn's message without a run) ends a turn without an assistant message `TURN_HANDLED_WITHOUT_RUN`.
//   A turn-interrupted record (`TURN_INTERRUPTED_TYPE`, appended by the service) ends its turn `interrupted`.
//   A step-stop record (`STEP_STOP_TYPE`: `RunHooks.afterStep` answered `stop`) ends its turn completed, a turn with a
//   schema `output_missing` unless a prune note followed its answer. The aborted answer Pi writes after it was no request to a model: it counts nowhere (no
//   item, position, model request or usage)
//   A prune note (`PRUNE_NOTE_TYPE`: pi-context-prune asks for one more step, only to prune) keeps its turn ended by the
//   answer before it, whatever that step does, unless the user steers it or the agent answers an injected context after it
// - Structured output (`structuredOutput.ts`): a user message carrying an output request gives its turn that schema
//   and a user item without the request; a completed turn with a schema answers the output read from its last
//   non-blank assistant text, or fails `output_invalid` / `output_missing`
// - A turn's usage sums its assistant messages' usage and each tool result message's `usage` (what a script used)
// - A model request is an assistant message of a turn: asked at the message's `timestamp`, ended at its entry's, which
//   only the entry holds, so the live path records it (`addModelRequest`) once Pi stored the message. Its usage is
//   null when Pi's counts are all zero (Pi's placeholder until the provider reports)
// - Context tokens: the last assistant usage that is no error or abort and counts tokens, as Pi computes them; 0
//   before the first, and again after a compaction until the next
// - Trap: the live path feeds a turn marker and a steer mark (`addEntry`, from `entry_appended`) before the user
//   message they place; a user message that opens a terminal turn needs its entry id, which only the stored path has
// Works with `sessionFile.ts` (entries and messages), `ids.ts` and `contextEdits.ts`.
import {
  EngineError,
  type Cursor,
  type HarnessId,
  type ImageId,
  type ImageRef,
  type InjectedContext,
  type InjectionOutcome,
  type Json,
  type JsonSchema,
  type ModelId,
  type ModelRequest,
  type Page,
  type SessionId,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type TurnUsage,
} from "harness-bridge";

import { contextEditItems, isContextEditRecord, isFoldRecord, type ContextEditRecord } from "./contextEdits";
import {
  blockItemId,
  decodeImageId,
  encodeImageId,
  encodeTurnId,
  messageItemId,
  nestedCallItemId,
  nestedResultItemId,
} from "./ids";
import {
  customMessageOf,
  type PiAssistantMessage,
  type PiCustomEntry,
  type PiCustomMessage,
  type PiEntry,
  type PiImageBlock,
  type PiToolResultMessage,
  type PiMessage,
  type PiNestedCallRecord,
  type PiStopReason,
  type PiTextBlock,
  type PiUsage,
} from "./sessionFile";
import { splitOutputRequest, structuredResultOf } from "./structuredOutput";
import { isPlainObject, pageOf, sourceOf } from "../values";

export const TURN_MARKER_TYPE = "harness-bridge.turn";
export const STEER_MARK_TYPE = "harness-bridge.steer";
export const INJECTED_CONTEXT_TYPE = "harness-bridge.injected-context";
export const TURN_HANDLED_TYPE = "harness-bridge.turn-handled";
export const STEP_STOP_TYPE = "harness-bridge.step-stop";
/** The custom message pi-context-prune adds after a turn's answer, before the step that prunes. */
export const PRUNE_NOTE_TYPE = "context-prune-note";
/** The record the service appends for a turn whose Pi it ended because the turn did not stop. */
export const TURN_INTERRUPTED_TYPE = "harness-bridge.turn-interrupted";

/** The result of a turn whose message Pi handled without a run: nothing ran, so nothing was used. */
export const TURN_HANDLED_WITHOUT_RUN: TurnResult = {
  status: "completed",
  usage: { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null },
};

/** The harness a `native` item names: Pi itself, whichever harness id the session runs under. */
const NATIVE_ITEM_HARNESS = "pi" as HarnessId;

const MODEL_CALL_FAILED = "The model call failed";

const REQUEST_OUTCOMES: Record<PiStopReason, ModelRequest["outcome"]> = {
  stop: "answered",
  length: "length",
  toolUse: "tool_calls",
  error: "failed",
  aborted: "interrupted",
};

const OUTCOMES: ReadonlySet<string> = new Set<InjectionOutcome>(["info", "success", "warning", "error"]);

/** `result`: `undefined` while the turn has no end in the conversation. */
export type Turn = { id: TurnId; key: string; result: TurnResult | undefined };

type TurnState = {
  key: string;
  id: TurnId;
  isStarted: boolean;
  messageCount: number;
  /** The last assistant message, while nothing after it says the turn goes on. */
  lastAssistant: PiAssistantMessage | undefined;
  /** The answer a prune note followed: it ends the turn. */
  notedAnswer: PiAssistantMessage | undefined;
  /** Pi handled the turn's message without a run (a turn-handled record). */
  isHandledWithoutRun: boolean;
  isEndedInterrupted: boolean;
  /** The turn was stopped after a step (a step-stop record): the abort that follows ends it completed. */
  isStoppedAfterStep: boolean;
  usage: TurnUsage;
  /** The schema the turn's output must match; `undefined` for a turn sent without one. */
  outputSchema: JsonSchema | undefined;
  /** The text of the turn's last assistant message holding non-blank text. */
  finalAssistantText: string | undefined;
};

/** Where a message goes: its turn, its position there, and whether it opens or steers that turn. */
type Placement = { key: string; position: number; kind: "joins" | "opens" | "steers" };

type Injection = { turnKey: string; context: InjectedContext };

/** A session's conversation fed message by message: its turns, items, context tokens and images. */
export class Conversation {
  readonly #session: SessionId;
  readonly #items: TranscriptItem[] = [];
  readonly #modelRequests: ModelRequest[] = [];
  readonly #foldRecords: ContextEditRecord[] = [];
  readonly #turnsByKey = new Map<string, TurnState>();
  readonly #startedTurns: TurnState[] = [];
  /** Steer mark timestamps no user message has taken yet, with their counts. */
  readonly #unmatchedSteers = new Map<number, number>();
  readonly #imagesById = new Map<string, PiImageBlock>();
  /** The last displayed custom message before any turn, until a turn starts. */
  #opening: { message: PiCustomMessage; at: string; entryId: string } | undefined;
  #contextTokens = 0;

  constructor(session: SessionId) {
    this.#session = session;
  }

  /** The items so far, oldest first. */
  get items(): readonly TranscriptItem[] {
    return this.#items;
  }

  /** The model requests of the turns so far, oldest first. */
  get modelRequests(): readonly ModelRequest[] {
    return this.#modelRequests;
  }

  /** The started turns, oldest first. */
  turns(): Turn[] {
    return this.#startedTurns.map((turn) => ({ id: turn.id, key: turn.key, result: resultOf(turn) }));
  }

  /** The turn new messages join; `undefined` before the first. */
  turnInProgress(): TurnId | undefined {
    return this.#startedTurns.at(-1)?.id;
  }

  /** The turn's usage so far. */
  turnUsage(key: string): TurnUsage {
    return { ...this.#turnState(key).usage };
  }

  contextTokens(): number {
    return this.#contextTokens;
  }

  /** The bytes of an image of this conversation; `not_found` for an unknown one. */
  image(id: ImageId): Uint8Array {
    const reference = decodeImageId(id);
    const block = reference.session === this.#session ? this.#imagesById.get(id) : undefined;
    if (block === undefined) throw new EngineError("not_found", `Unknown image ${id}`);
    return new Uint8Array(Buffer.from(block.data, "base64"));
  }

  /** Feeds one entry of the active branch; answers the items it adds. */
  addEntry(entry: PiEntry): TranscriptItem[] {
    switch (entry.type) {
      case "message": {
        const items = this.addMessage(entry.message, messageAt(entry.message), entry.id);
        if (entry.message.role === "assistant") this.addModelRequest(entry.message, entry.timestamp);
        return items;
      }
      case "custom_message": {
        const message = customMessageOf(entry);
        return this.addMessage(message, messageAt(message), entry.id);
      }
      case "custom":
        this.#addCustomEntry(entry);
        return [];
      case "compaction":
        this.#contextTokens = 0;
        return [];
      default:
        return [];
    }
  }

  /**
   * Records the request behind an assistant message already fed, which ended at `endedAt`; answers it, or
   * `undefined` for a message outside every turn.
   */
  addModelRequest(message: PiAssistantMessage, endedAt: string): ModelRequest | undefined {
    const turn = this.turnInProgress();
    if (turn === undefined || this.#isStepStopAbort(message)) return undefined;
    const request = modelRequestOf(message, turn, endedAt);
    this.#modelRequests.push(request);
    return request;
  }

  /** Starts the turn of an engine-chosen key (what a turn marker records). */
  startTurn(key: string): TurnId {
    const turn = this.#turnState(key);
    if (!turn.isStarted) {
      turn.isStarted = true;
      this.#startedTurns.push(turn);
    }
    return turn.id;
  }

  /** Records a steer mark: the user message with this `timestamp` (ms) belongs to the turn in progress. */
  noteSteer(timestamp: number): void {
    this.#unmatchedSteers.set(timestamp, (this.#unmatchedSteers.get(timestamp) ?? 0) + 1);
  }

  /**
   * Feeds one finished message; answers its items. `at`: see the header. `entryId`: the message's entry id, needed
   * only by a message that opens a terminal turn.
   */
  addMessage(message: PiMessage, at: string, entryId: string | null): TranscriptItem[] {
    if (this.#isStepStopAbort(message)) return [];
    const isBeforeAnyTurn = this.#startedTurns.length === 0;
    if (isBeforeAnyTurn && entryId !== null && message.role === "assistant") {
      const opening = this.#opening;
      this.startTurn(opening?.entryId ?? entryId);
      const openingItems = opening === undefined ? [] : this.addMessage(opening.message, opening.at, opening.entryId);
      return [...openingItems, ...this.addMessage(message, at, entryId)];
    }
    const placement = this.#placementOf(message, entryId);
    if (placement === undefined) {
      if (message.role === "custom" && message.display && entryId !== null) this.#opening = { message, at, entryId };
      return [];
    }
    const items = this.#itemsAt(message, placement, at);
    this.#commit(message, placement, items, at);
    return items;
  }

  /** The items a message still streaming would give if it ended as it is now; changes nothing. */
  previewMessage(message: PiMessage, at: string): TranscriptItem[] {
    const placement = this.#placementOf(message, null);
    return placement === undefined ? [] : this.#itemsAt(message, placement, at);
  }

  /** Whether `message` is the answer Pi writes, aborted, when a step's `stop` ends the turn in progress. */
  #isStepStopAbort(message: PiMessage): boolean {
    const isStopped = this.#startedTurns.at(-1)?.isStoppedAfterStep === true;
    return isStopped && message.role === "assistant" && message.stopReason === "aborted";
  }

  #addCustomEntry(entry: PiCustomEntry): void {
    const data = isPlainObject(entry.data) ? entry.data : {};
    if (entry.customType === TURN_MARKER_TYPE && typeof data.turn === "string") this.startTurn(data.turn);
    if (entry.customType === STEER_MARK_TYPE && typeof data.timestamp === "number") this.noteSteer(data.timestamp);
    if (entry.customType === TURN_HANDLED_TYPE && typeof data.turn === "string") {
      this.#turnState(data.turn).isHandledWithoutRun = true;
    }
    if (entry.customType === TURN_INTERRUPTED_TYPE && typeof data.turn === "string") {
      this.#turnState(data.turn).isEndedInterrupted = true;
    }
    const inProgress = this.#startedTurns.at(-1);
    if (entry.customType === STEP_STOP_TYPE && inProgress !== undefined) inProgress.isStoppedAfterStep = true;
  }

  #turnState(key: string): TurnState {
    const known = this.#turnsByKey.get(key);
    if (known !== undefined) return known;
    const turn: TurnState = {
      key,
      id: encodeTurnId(this.#session, key),
      isStarted: false,
      messageCount: 0,
      lastAssistant: undefined,
      notedAnswer: undefined,
      isHandledWithoutRun: false,
      isEndedInterrupted: false,
      isStoppedAfterStep: false,
      usage: noUsage(),
      outputSchema: undefined,
      finalAssistantText: undefined,
    };
    this.#turnsByKey.set(key, turn);
    return turn;
  }

  #placementOf(message: PiMessage, entryId: string | null): Placement | undefined {
    const inProgress = this.#startedTurns.at(-1);
    const joining = (turn: TurnState, kind: Placement["kind"] = "joins"): Placement => ({
      key: turn.key,
      position: turn.messageCount,
      kind,
    });
    switch (message.role) {
      case "user": {
        if (inProgress !== undefined && inProgress.messageCount === 0) return joining(inProgress);
        const isSteered = inProgress !== undefined && this.#unmatchedSteers.has(message.timestamp);
        if (isSteered) return joining(inProgress, "steers");
        if (entryId === null) throw new Error("A user message that opens a terminal turn needs its entry id");
        return { key: entryId, position: 0, kind: "opens" };
      }
      case "custom": {
        const injection = injectionOf(message);
        if (injection !== undefined) {
          const position = this.#turnsByKey.get(injection.turnKey)?.messageCount ?? 0;
          return { key: injection.turnKey, position, kind: "joins" };
        }
        return inProgress === undefined ? undefined : joining(inProgress);
      }
      case "assistant":
      case "toolResult":
        return inProgress === undefined ? undefined : joining(inProgress);
      default:
        return undefined;
    }
  }

  #itemsAt(message: PiMessage, placement: Placement, at: string): TranscriptItem[] {
    const turn = encodeTurnId(this.#session, placement.key);
    const id = messageItemId(placement.key, placement.position);
    const header = { id, turn, at };
    switch (message.role) {
      case "user": {
        const blocks = typeof message.content === "string" ? [textBlock(message.content)] : message.content;
        const imageRefs = this.#imageRefsOf(id, blocks);
        let imageIndex = 0;
        const content = blocks.map((block) =>
          block.type === "text"
            ? { type: "text" as const, text: splitOutputRequest(block.text).text }
            : { type: "image" as const, image: imageRefs[imageIndex++]! },
        );
        return [{ ...header, type: "user", content }];
      }
      case "assistant":
        return message.content.flatMap((block, index): TranscriptItem[] => {
          const blockHeader = { ...header, id: blockItemId(placement.key, placement.position, index) };
          if (block.type === "text") return [{ ...blockHeader, type: "assistant", text: block.text }];
          if (block.type === "thinking") return [{ ...blockHeader, type: "reasoning", text: block.thinking }];
          return [{ ...blockHeader, type: "tool_call", callId: block.id, name: block.name, input: block.arguments }];
        });
      case "toolResult": {
        const output = message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).concat(leftOutImagesNote(message)).join("\n");
        const images = this.#imageRefsOf(id, resultImagesOf(message));
        const imageField = images.length === 0 ? {} : { images };
        const { patch, card } = isPlainObject(message.details) ? message.details : {};
        const diffField = typeof patch === "string" && patch !== "" ? { diff: patch } : {};
        const cardField = card === undefined || card === null ? {} : { card };
        const durationField = message.durationMs === undefined ? {} : { durationMs: message.durationMs };
        const nestedCalls = message.nestedCalls?.calls ?? [];
        const nestedItems = nestedCalls.flatMap((record) =>
          nestedCallItems(placement.key, record, message.toolCallId, turn, at),
        );
        return [
          ...nestedItems,
          { ...header, type: "tool_result", callId: message.toolCallId, output, isError: message.isError, ...diffField, ...cardField, ...durationField, ...imageField },
        ];
      }
      case "custom": {
        const injection = injectionOf(message);
        if (injection !== undefined) return [{ ...header, type: "context_injected", ...injection.context }];
        if (isContextEditRecord(message.customType)) {
          return contextEditItems(contextEditRecordOf(message, header), this.#items, this.#foldRecords) ?? [];
        }
        const isMalformedInjection = message.customType === INJECTED_CONTEXT_TYPE;
        if (isMalformedInjection || !message.display) return [];
        const kind = `custom/${message.customType}`;
        return [{ ...header, type: "native", harness: NATIVE_ITEM_HARNESS, kind, data: nativeDataOf(message) }];
      }
      default:
        return [];
    }
  }

  #imageRefsOf(itemId: string, blocks: readonly (PiTextBlock | PiImageBlock)[]): ImageRef[] {
    return imageBlocksOf(blocks).map((block, index) => ({
      id: encodeImageId(this.#session, itemId, index),
      mimeType: block.mimeType,
    }));
  }

  #commit(message: PiMessage, placement: Placement, items: readonly TranscriptItem[], at: string): void {
    if (placement.kind === "opens") this.startTurn(placement.key);
    if (placement.kind === "steers" && message.role === "user") this.#takeSteer(message.timestamp);
    const turn = this.#turnState(placement.key);
    turn.messageCount++;
    this.#items.push(...items);

    switch (message.role) {
      case "user":
        if (placement.kind === "steers") {
          turn.lastAssistant = undefined;
          turn.notedAnswer = undefined;
        }
        turn.outputSchema = outputSchemaOf(message.content) ?? turn.outputSchema;
        this.#keepImages(messageItemId(placement.key, placement.position), message.content);
        return;
      case "toolResult":
        turn.lastAssistant = undefined;
        if (message.usage !== undefined) addUsage(turn.usage, message.usage);
        this.#keepImages(messageItemId(placement.key, placement.position), resultImagesOf(message));
        return;
      case "assistant":
        turn.lastAssistant = message;
        if (turn.notedAnswer === undefined) turn.finalAssistantText = nonBlankTextOf(message) ?? turn.finalAssistantText;
        addUsage(turn.usage, message.usage);
        if (isContextCounting(message)) this.#contextTokens = contextTokensOf(message.usage);
        return;
      case "custom":
        if (message.customType === PRUNE_NOTE_TYPE) turn.notedAnswer ??= turn.lastAssistant;
        if (injectionOf(message) !== undefined && turn.notedAnswer !== undefined && !turn.isStoppedAfterStep) {
          // New work: the answer still ends the turn until the agent reacts, then its last message does again.
          turn.lastAssistant = turn.notedAnswer;
          turn.notedAnswer = undefined;
        }
        if (isFoldRecord(message.customType)) {
          const header = { id: messageItemId(placement.key, placement.position), turn: turn.id, at };
          this.#foldRecords.push(contextEditRecordOf(message, header));
        }
        return;
    }
  }

  #takeSteer(timestamp: number): void {
    const count = this.#unmatchedSteers.get(timestamp) ?? 0;
    if (count <= 1) this.#unmatchedSteers.delete(timestamp);
    else this.#unmatchedSteers.set(timestamp, count - 1);
  }

  #keepImages(itemId: string, content: string | readonly (PiTextBlock | PiImageBlock)[]): void {
    if (typeof content === "string") return;
    for (const [index, block] of imageBlocksOf(content).entries()) {
      this.#imagesById.set(encodeImageId(this.#session, itemId, index), block);
    }
  }
}

/** The conversation of a session file's active branch, root first. */
export function readConversation(session: SessionId, branch: readonly PiEntry[]): Conversation {
  const conversation = new Conversation(session);
  // A steer mark may lie after the user message it names, so every mark is known before the first message.
  for (const entry of branch) {
    if (isSteerMark(entry)) conversation.addEntry(entry);
  }
  for (const entry of branch) {
    if (!isSteerMark(entry)) conversation.addEntry(entry);
  }
  return conversation;
}

/** The `at` of a message's items: its own `timestamp` as ISO 8601. */
export function messageAt(message: PiMessage): string {
  return new Date(message.timestamp).toISOString();
}

/** One page of `items`; a `Cursor` is the decimal offset of the page's first item. */
export function transcriptPage(
  items: readonly TranscriptItem[],
  opts: { cursor?: Cursor; limit?: number } = {},
): Page<TranscriptItem> {
  return pageOf(items, opts);
}

function isSteerMark(entry: PiEntry): boolean {
  return entry.type === "custom" && entry.customType === STEER_MARK_TYPE;
}

function resultOf(turn: TurnState): TurnResult | undefined {
  const end = turn.notedAnswer ?? turn.lastAssistant;
  if (turn.isEndedInterrupted) return { status: "interrupted" };
  if (turn.isStoppedAfterStep) {
    const usage = { ...turn.usage };
    if (turn.outputSchema === undefined) return { status: "completed", usage };
    const answerText = turn.notedAnswer === undefined ? undefined : turn.finalAssistantText;
    return structuredResultOf(turn.id, turn.outputSchema, answerText, usage);
  }
  if (end === undefined) return turn.isHandledWithoutRun ? TURN_HANDLED_WITHOUT_RUN : undefined;
  switch (end.stopReason) {
    case "toolUse":
      return undefined;
    case "aborted":
      return { status: "interrupted" };
    case "error":
      return { status: "failed", reason: "error", message: end.errorMessage ?? MODEL_CALL_FAILED };
    default: {
      const usage = { ...turn.usage };
      if (turn.outputSchema === undefined) return { status: "completed", usage };
      return structuredResultOf(turn.id, turn.outputSchema, turn.finalAssistantText, usage);
    }
  }
}

function modelRequestOf(message: PiAssistantMessage, turn: TurnId, endedAt: string): ModelRequest {
  const { cost } = message.usage;
  const isUsageReported = contextTokensOf(message.usage) > 0;
  const usage = noUsage();
  addUsage(usage, message.usage);
  const costsUsd =
    cost === undefined
      ? null
      : { input: cost.input, output: cost.output, cacheRead: cost.cacheRead, cacheWrite: cost.cacheWrite };
  const outcome = REQUEST_OUTCOMES[message.stopReason];
  return {
    turn,
    model: `${message.provider}/${message.model}` as ModelId,
    startedAt: messageAt(message),
    endedAt,
    usage: isUsageReported ? usage : null,
    costsUsd: isUsageReported ? costsUsd : null,
    callIds: message.content.flatMap((block) => (block.type === "toolCall" ? [block.id] : [])),
    outcome,
    ...(outcome === "failed" ? { error: message.errorMessage ?? MODEL_CALL_FAILED } : {}),
  };
}

function noUsage(): TurnUsage {
  return { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };
}

/** The schema a user message's output request names; `undefined` when it carries none. */
function outputSchemaOf(content: string | readonly (PiTextBlock | PiImageBlock)[]): JsonSchema | undefined {
  const blocks = typeof content === "string" ? [textBlock(content)] : content;
  const texts = blocks.flatMap((block) => (block.type === "text" ? [block.text] : []));
  return texts.map((text) => splitOutputRequest(text).schema).find((schema) => schema !== undefined);
}

/** An assistant message's text blocks joined; `undefined` when they hold only whitespace. */
function nonBlankTextOf(message: PiAssistantMessage): string | undefined {
  const text = message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("");
  return text.trim() === "" ? undefined : text;
}

/** The items of one nested call as Pi's record keeps it: its call, and its result unless it did not finish. */
function nestedCallItems(
  turnKey: string,
  record: PiNestedCallRecord,
  carryingCallId: string,
  turn: TurnId,
  at: string,
): TranscriptItem[] {
  const callId = record.id;
  // Pi writes `<callerId>/<n>`; the carrying tool result's call is the fallback for an id without a `/`
  const parentCallId = callId.includes("/") ? callId.slice(0, callId.lastIndexOf("/")) : carryingCallId;
  const input = record.arguments ?? null;
  const callItem: TranscriptItem = {
    id: nestedCallItemId(turnKey, callId),
    turn,
    at,
    type: "tool_call",
    callId,
    name: record.name,
    input,
    parentCallId,
  };
  if (record.status === "unfinished") return [callItem];
  const isError = record.status === "error";
  const output = isError ? (record.error ?? "") : "";
  const resultId = nestedResultItemId(turnKey, callId);
  return [callItem, { id: resultId, turn, at, type: "tool_result", callId, output, isError, parentCallId }];
}

/** Adds one message's Pi `usage` (an assistant's, or what a tool used) to `sum`, as a turn's result sums it. */
export function addUsage(sum: TurnUsage, usage: PiUsage): void {
  sum.inputTokens += usage.input;
  sum.outputTokens += usage.output;
  sum.cacheReadTokens += usage.cacheRead;
  sum.cacheWriteTokens += usage.cacheWrite;
  const cost = usage.cost?.total;
  if (typeof cost === "number") sum.costUsd = (sum.costUsd ?? 0) + cost;
}

/** Whether Pi counts the message's usage as the context's size. */
function isContextCounting(message: PiAssistantMessage): boolean {
  const isFailed = message.stopReason === "aborted" || message.stopReason === "error";
  return !isFailed && contextTokensOf(message.usage) > 0;
}

/** The context size a message's usage stands for, as Pi computes it. */
export function contextTokensOf(usage: PiUsage): number {
  return usage.totalTokens || usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
}

function contextEditRecordOf(message: PiCustomMessage, header: ContextEditRecord["header"]): ContextEditRecord {
  return { header, customType: message.customType, content: message.content as Json, details: message.details };
}

/** What a custom message's `native` item holds; `details` is null when the message has none. */
function nativeDataOf({ content, details, display }: PiCustomMessage): Json {
  return { content: content as Json, details: details ?? null, display };
}

/** The injected context a custom message carries, with the turn it belongs to; `undefined` for any other message. */
function injectionOf(message: PiCustomMessage): Injection | undefined {
  if (message.customType !== INJECTED_CONTEXT_TYPE || !isPlainObject(message.details)) return undefined;
  const { turn, text, summary, outcome, react, key } = message.details;
  const source = sourceOf(message.details.source);
  const isInjection =
    typeof turn === "string" &&
    typeof text === "string" &&
    typeof summary === "string" &&
    typeof outcome === "string" &&
    OUTCOMES.has(outcome) &&
    typeof react === "boolean" &&
    source !== undefined;
  if (!isInjection) return undefined;
  const context = { text, summary, outcome: outcome as InjectionOutcome, source, react };
  return { turnKey: turn, context: typeof key === "string" ? { ...context, key } : context };
}

/** Tells the reader of images of nested calls that were not kept; the model never saw this line. */
function leftOutImagesNote({ details }: PiToolResultMessage): string[] {
  const count = isPlainObject(details) ? details.nestedImagesLeftOut : undefined;
  if (typeof count !== "number") return [];
  return [`[${count} earlier ${count === 1 ? "image" : "images"} of this script not kept, only the latest are shown]`];
}

/** The images of a tool result, then those of its nested calls it did not return (`piExtension.ts` keeps them). */
function resultImagesOf({ content, details }: PiToolResultMessage): PiImageBlock[] {
  const nested = isPlainObject(details) && Array.isArray(details.nestedImages) ? details.nestedImages : [];
  return [...imageBlocksOf(content), ...(nested as PiImageBlock[])];
}

function imageBlocksOf(blocks: readonly (PiTextBlock | PiImageBlock)[]): PiImageBlock[] {
  return blocks.filter((block): block is PiImageBlock => block.type === "image");
}

function textBlock(text: string): PiTextBlock {
  return { type: "text", text };
}
