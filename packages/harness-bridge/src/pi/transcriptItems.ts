// Maps a Pi conversation, stored or streamed, to turns with their results, transcript items and model requests. Both
// ways give the same items when the same messages and records are fed in the same order.
import {
  EngineError,
  type HarnessId,
  type ImageId,
  type ImageRef,
  type InjectedContext,
  type InjectionOutcome,
  type Json,
  type JsonSchema,
  type ModelId,
  type ModelRequest,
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
import { INJECTED_CONTEXT_TYPE, STEER_MARK_TYPE, STEP_STOP_TYPE, TURN_HANDLED_TYPE, TURN_MARKER_TYPE } from "./piExtension";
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
import { newTurnProgress, progressAfter, turnEndOf, type TurnEvent, type TurnProgress } from "./turnEnd";
import { isPlainObject, sourceOf } from "../values";

/** The custom message pi-context-prune adds after a turn's answer, before the step that prunes. */
export const PRUNE_NOTE_TYPE = "context-prune-note";
/** The record the service appends for a turn whose Pi it ended because the turn did not stop. */
export const TURN_INTERRUPTED_TYPE = "harness-bridge.turn-interrupted";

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
  progress: TurnProgress<PiAssistantMessage>;
  usage: TurnUsage;
  outputSchema: JsonSchema | undefined;
  /** The last non-blank text the agent wrote; what it writes in a step that only prunes does not count. */
  finalAssistantText: string | undefined;
};

/** Where a message goes in the conversation. */
type Placement = { key: string; position: number; kind: "joins" | "opens" | "steers" };

type Injection = { turnKey: string; context: InjectedContext };

/**
 * A session's conversation, fed message by message in the order of its active branch. A turn marker or steer mark has
 * to be fed before the user message it is about.
 */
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
  #opening: { message: PiCustomMessage; entryId: string } | undefined;
  #contextTokens = 0;

  constructor(session: SessionId) {
    this.#session = session;
  }

  /** Oldest first, as `modelRequests` and `turns`. */
  get items(): readonly TranscriptItem[] {
    return this.#items;
  }

  get modelRequests(): readonly ModelRequest[] {
    return this.#modelRequests;
  }

  turns(): Turn[] {
    return this.#startedTurns.map((turn) => ({ id: turn.id, key: turn.key, result: resultOf(turn) }));
  }

  /** The turn new messages join; `undefined` before the first. */
  turnInProgress(): TurnId | undefined {
    return this.#startedTurns.at(-1)?.id;
  }

  turnUsage(key: string): TurnUsage {
    return { ...this.#turnState(key).usage };
  }

  /** The size of the context as the model last reported it; 0 before the first report and after a compaction. */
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
        const items = this.addMessage(entry.message, entry.id);
        if (entry.message.role === "assistant") this.addModelRequest(entry.message, entry.timestamp);
        return items;
      }
      case "custom_message":
        return this.addMessage(customMessageOf(entry), entry.id);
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

  #startTurn(key: string): void {
    const turn = this.#turnState(key);
    if (!turn.isStarted) {
      turn.isStarted = true;
      this.#startedTurns.push(turn);
    }
  }

  #noteSteer(timestamp: number): void {
    this.#unmatchedSteers.set(timestamp, (this.#unmatchedSteers.get(timestamp) ?? 0) + 1);
  }

  /**
   * Feeds one finished message; answers its items. `entryId`: `null` for a message not stored yet, which works for
   * every message but one that opens a turn without a turn marker.
   */
  addMessage(message: PiMessage, entryId: string | null): TranscriptItem[] {
    if (this.#isStepStopAbort(message)) return [];
    const isBeforeAnyTurn = this.#startedTurns.length === 0;
    if (isBeforeAnyTurn && entryId !== null && message.role === "assistant") {
      // A terminal Pi's conversation that a skill opened has no user message to open the turn.
      const opening = this.#opening;
      this.#startTurn(opening?.entryId ?? entryId);
      const openingItems = opening === undefined ? [] : this.addMessage(opening.message, opening.entryId);
      return [...openingItems, ...this.addMessage(message, entryId)];
    }
    const placement = this.#placementOf(message, entryId);
    if (placement === undefined) {
      if (message.role === "custom" && message.display && entryId !== null) this.#opening = { message, entryId };
      return [];
    }
    const items = this.#itemsAt(message, placement);
    this.#commit(message, placement, items);
    return items;
  }

  /** The items a message still streaming would give if it ended as it is now; changes nothing. */
  previewMessage(message: PiMessage): TranscriptItem[] {
    const placement = this.#placementOf(message, null);
    return placement === undefined ? [] : this.#itemsAt(message, placement);
  }

  /** Whether `message` is the aborted answer Pi writes when a turn is stopped after a step; no model was asked for it. */
  #isStepStopAbort(message: PiMessage): boolean {
    const isStopped = this.#startedTurns.at(-1)?.progress.isStoppedAfterStep === true;
    return isStopped && message.role === "assistant" && message.stopReason === "aborted";
  }

  #addCustomEntry(entry: PiCustomEntry): void {
    const data = isPlainObject(entry.data) ? entry.data : {};
    if (entry.customType === TURN_MARKER_TYPE && typeof data.turn === "string") this.#startTurn(data.turn);
    if (entry.customType === STEER_MARK_TYPE && typeof data.timestamp === "number") this.#noteSteer(data.timestamp);
    if (entry.customType === TURN_HANDLED_TYPE && typeof data.turn === "string") {
      continueTurn(this.#turnState(data.turn), { type: "handled_without_run" });
    }
    if (entry.customType === TURN_INTERRUPTED_TYPE && typeof data.turn === "string") {
      continueTurn(this.#turnState(data.turn), { type: "interrupted" });
    }
    const inProgress = this.#startedTurns.at(-1);
    if (entry.customType === STEP_STOP_TYPE && inProgress !== undefined) {
      continueTurn(inProgress, { type: "stopped_after_step" });
    }
  }

  #turnState(key: string): TurnState {
    const known = this.#turnsByKey.get(key);
    if (known !== undefined) return known;
    const turn: TurnState = {
      key,
      id: encodeTurnId(this.#session, key),
      isStarted: false,
      messageCount: 0,
      progress: newTurnProgress(),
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

  #itemsAt(message: PiMessage, placement: Placement): TranscriptItem[] {
    const turn = encodeTurnId(this.#session, placement.key);
    const id = messageItemId(placement.key, placement.position);
    const at = messageAt(message);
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
        const nestedItems = nestedCalls.flatMap((record) => nestedCallItems(placement.key, record, turn, at));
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

  #commit(message: PiMessage, placement: Placement, items: readonly TranscriptItem[]): void {
    if (placement.kind === "opens") this.#startTurn(placement.key);
    if (placement.kind === "steers" && message.role === "user") this.#takeSteer(message.timestamp);
    const turn = this.#turnState(placement.key);
    turn.messageCount++;
    this.#items.push(...items);

    switch (message.role) {
      case "user":
        if (placement.kind === "steers") continueTurn(turn, { type: "steered" });
        turn.outputSchema = outputSchemaOf(message.content) ?? turn.outputSchema;
        this.#keepImages(messageItemId(placement.key, placement.position), message.content);
        return;
      case "toolResult":
        continueTurn(turn, { type: "tool_result" });
        if (message.usage !== undefined) addUsage(turn.usage, message.usage);
        this.#keepImages(messageItemId(placement.key, placement.position), resultImagesOf(message));
        return;
      case "assistant":
        continueTurn(turn, { type: "answered", answer: message });
        if (!turn.progress.isPruningAfterAnswer) {
          turn.finalAssistantText = nonBlankTextOf(message) ?? turn.finalAssistantText;
        }
        addUsage(turn.usage, message.usage);
        if (isContextCounting(message)) this.#contextTokens = contextTokensOf(message.usage);
        return;
      case "custom":
        if (message.customType === PRUNE_NOTE_TYPE) continueTurn(turn, { type: "prune_requested" });
        if (injectionOf(message) !== undefined) continueTurn(turn, { type: "context_injected" });
        if (isFoldRecord(message.customType)) {
          const id = messageItemId(placement.key, placement.position);
          const header = { id, turn: turn.id, at: messageAt(message) };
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
  // A stored steer mark may lie after the user message it names.
  for (const entry of branch) {
    if (isSteerMark(entry)) conversation.addEntry(entry);
  }
  for (const entry of branch) {
    if (!isSteerMark(entry)) conversation.addEntry(entry);
  }
  return conversation;
}

function messageAt(message: PiMessage): string {
  return new Date(message.timestamp).toISOString();
}

function isSteerMark(entry: PiEntry): boolean {
  return entry.type === "custom" && entry.customType === STEER_MARK_TYPE;
}

function continueTurn(turn: TurnState, event: TurnEvent<PiAssistantMessage>): void {
  turn.progress = progressAfter(turn.progress, event);
}

function resultOf(turn: TurnState): TurnResult | undefined {
  const { answer, isPruningAfterAnswer } = turn.progress;
  switch (turnEndOf(turn.progress)) {
    case "open":
      return undefined;
    case "interrupted":
      return { status: "interrupted" };
    case "failed":
      return { status: "failed", reason: "error", message: answer?.errorMessage ?? MODEL_CALL_FAILED };
    case "handled_without_run":
      return TURN_HANDLED_WITHOUT_RUN;
    case "answered":
      return completedResultOf(turn, turn.finalAssistantText);
    case "stopped_after_step":
      return completedResultOf(turn, isPruningAfterAnswer ? turn.finalAssistantText : undefined);
  }
}

function completedResultOf(turn: TurnState, answerText: string | undefined): TurnResult {
  const usage = { ...turn.usage };
  if (turn.outputSchema === undefined) return { status: "completed", usage };
  return structuredResultOf(turn.id, turn.outputSchema, answerText, usage);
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

export function noUsage(): TurnUsage {
  return { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };
}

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

/** The items of a call a tool made while it ran: the call, and its result unless it did not finish. */
function nestedCallItems(turnKey: string, record: PiNestedCallRecord, turn: TurnId, at: string): TranscriptItem[] {
  const callId = record.id;
  const parentCallId = callId.slice(0, callId.lastIndexOf("/"));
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

export function addUsage(sum: TurnUsage, usage: PiUsage): void {
  const cost = usage.cost?.total;
  addTurnUsage(sum, {
    inputTokens: usage.input,
    outputTokens: usage.output,
    cacheReadTokens: usage.cacheRead,
    cacheWriteTokens: usage.cacheWrite,
    costUsd: typeof cost === "number" ? cost : null,
  });
}

/** Adds `usage` to `sum`, whose cost stays `null` until a usage names one. */
export function addTurnUsage(sum: TurnUsage, usage: TurnUsage): void {
  sum.inputTokens += usage.inputTokens;
  sum.outputTokens += usage.outputTokens;
  sum.cacheReadTokens += usage.cacheReadTokens;
  sum.cacheWriteTokens += usage.cacheWriteTokens;
  if (usage.costUsd !== null) sum.costUsd = (sum.costUsd ?? 0) + usage.costUsd;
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

/** The line that tells the reader, never the model, how many images of nested calls were not kept. */
function leftOutImagesNote({ details }: PiToolResultMessage): string[] {
  const count = isPlainObject(details) ? details.nestedImagesLeftOut : undefined;
  if (typeof count !== "number") return [];
  return [`[${count} earlier ${count === 1 ? "image" : "images"} of this script not kept, only the latest are shown]`];
}

/** The images of a tool result, then those of its nested calls that it did not return. */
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
