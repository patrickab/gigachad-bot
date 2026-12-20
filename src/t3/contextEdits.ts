// Context folds and prunes on the t3 fork (capabilities `contextFold`, `contextPrune`): Pi's fold and prune records
// as `context_folded` and `context_pruned` transcript items. Pure: `transcriptItems.ts` calls it per fork item.
// - The records are pi-context-prune's custom messages, which the fork stores as `dynamic_tool` items named
//   `pi.custom/context-fold` / `pi.custom/context-prune-summary` (input `{ content }`, output `{ details, display }`)
// - Prune: one `context_pruned` item (id = the record's id), `callIds` from `details.toolCallRefs[].toolCallId`
//   (Pi's tool call ids, which the adapter uses as `callId`), summary = the message content
// - Fold: one `context_folded` item per fold of `details.folds` (an older record is one fold itself); the first takes
//   the record's id, the n-th (n > 0) `<id>#fold-<n>`. Pi names a fold's range by turn numbers (its user messages
//   on the branch, 1-based) and the times its first and last user messages were received. Resolution counts the
//   user items before the record: `from` is the id of the user item opening `fromTurn`, `to` the id of the item
//   before the user item after `toTurn`, else the record's id. A fold time must fall at or after its counted user
//   item and before the next user item; a fold without times is matched by counting alone
// - Trap: Pi counts its own branch, the fork's transcript need not match it (a rewind, an import, a lost steer).
//   Any fold that does not resolve, or malformed details, leave the whole record unmapped: the caller keeps it a
//   tool_call + tool_result, never a wrong range. `freedTokens` is null: Pi reports characters, not tokens
// Works with `transcriptItems.ts` (calls `contextEditItems`) and `engine.ts`, which assembles the engine's and each
// harness's capabilities from `CAPABILITIES` / `UNPROVEN_CAPABILITIES_BY_HARNESS`.
import type { Capability, Json, TranscriptItem, TurnId } from "harness-bridge";

import type { UnprovenCapabilitiesByHarness } from "./turnControl";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["contextFold", "contextPrune"]);

/** Only Pi has pi-context-prune. */
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["contextFold", "contextPrune"],
  "codex-bare": ["contextFold", "contextPrune"],
};

const FOLD_RECORD_TOOL_NAME = "pi.custom/context-fold";
const PRUNE_RECORD_TOOL_NAME = "pi.custom/context-prune-summary";
const FOLD_ID_INFIX = "#fold-";

/** A fold or prune record as the fork stores it: the custom message's content and details. */
export type ContextEditRecord = {
  header: { id: string; turn: TurnId; at: string };
  toolName: string;
  content: Json | undefined;
  details: Json | undefined;
};

/** One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages. */
export type FoldSpan = { fromTurn: number; toTurn: number; fromTs?: number; toTs?: number };

type Fold = FoldSpan & { summary: string };
type JsonRecord = { [key: string]: Json };

export function isContextEditRecord(toolName: string | null): boolean {
  return isFoldRecord(toolName) || toolName === PRUNE_RECORD_TOOL_NAME;
}

/** Whether the record needs the session's items before it to map (`contextEditItems`). */
export function isFoldRecord(toolName: string | null): boolean {
  return toolName === FOLD_RECORD_TOOL_NAME;
}

/**
 * The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve.
 * `precedingItems`: the session's transcript items before the record, oldest first.
 */
export function contextEditItems(
  record: ContextEditRecord,
  precedingItems: readonly TranscriptItem[],
): TranscriptItem[] | undefined {
  const summary = contentText(record.content);
  if (summary === undefined || !isJsonRecord(record.details)) return undefined;
  if (record.toolName === PRUNE_RECORD_TOOL_NAME) {
    const callIds = prunedCallIdsOf(record.details);
    if (callIds === undefined) return undefined;
    return [{ ...record.header, type: "context_pruned", callIds, summary, freedTokens: null }];
  }
  return foldItems(record, record.details, precedingItems);
}

function foldItems(
  record: ContextEditRecord,
  details: JsonRecord,
  precedingItems: readonly TranscriptItem[],
): TranscriptItem[] | undefined {
  const folds = foldsOf(details);
  if (folds === undefined) return undefined;
  const items: TranscriptItem[] = [];
  for (const [index, fold] of folds.entries()) {
    const range = resolveFoldRange(fold, precedingItems, record.header.id);
    if (range === undefined) return undefined;
    const id = index === 0 ? record.header.id : `${record.header.id}${FOLD_ID_INFIX}${index}`;
    items.push({ ...record.header, id, type: "context_folded", ...range, summary: fold.summary, freedTokens: null });
  }
  return items;
}

/**
 * The transcript item ids a fold spans, counted by user items; `undefined` when the turns are not among them or a
 * fold time does not fall into its counted turn.
 */
export function resolveFoldRange(
  fold: FoldSpan,
  precedingItems: readonly TranscriptItem[],
  recordItemId: string,
): { from: string; to: string } | undefined {
  const userItemIndexes = precedingItems.flatMap((item, index) => (item.type === "user" ? [index] : []));
  const { fromTurn, toTurn } = fold;
  const isCountedRange =
    Number.isInteger(fromTurn) && Number.isInteger(toTurn) && 1 <= fromTurn && fromTurn <= toTurn && toTurn <= userItemIndexes.length;
  if (!isCountedRange) return undefined;

  const isTimeInTurn = (turn: number, time: number | undefined) => {
    if (time === undefined) return true;
    const openedAt = Date.parse(precedingItems[userItemIndexes[turn - 1]!]!.at);
    const nextUserIndex = userItemIndexes[turn];
    const nextOpenedAt = nextUserIndex === undefined ? Infinity : Date.parse(precedingItems[nextUserIndex]!.at);
    return openedAt <= time && time < nextOpenedAt;
  };
  if (!isTimeInTurn(fromTurn, fold.fromTs) || !isTimeInTurn(toTurn, fold.toTs)) return undefined;

  const from = precedingItems[userItemIndexes[fromTurn - 1]!]!.id;
  const userIndexAfterRange = userItemIndexes[toTurn];
  const to = userIndexAfterRange === undefined ? recordItemId : precedingItems[userIndexAfterRange - 1]!.id;
  return { from, to };
}

/** The folds of a record's details: `{ folds: [...] }`, or one fold as the details themselves (older records). */
function foldsOf(details: JsonRecord): Fold[] | undefined {
  const candidates = Array.isArray(details.folds) ? details.folds : [details];
  const folds = candidates.flatMap((candidate) => {
    const fold = foldOf(candidate);
    return fold === undefined ? [] : [fold];
  });
  const isEveryFoldValid = candidates.length > 0 && folds.length === candidates.length;
  return isEveryFoldValid ? folds : undefined;
}

function foldOf(candidate: Json): Fold | undefined {
  if (!isJsonRecord(candidate)) return undefined;
  const { summary, fromTurn, toTurn, fromTs, toTs } = candidate;
  const isFold =
    typeof summary === "string" &&
    typeof fromTurn === "number" &&
    typeof toTurn === "number" &&
    isOptionalNumber(fromTs) &&
    isOptionalNumber(toTs);
  if (!isFold) return undefined;
  return { summary, fromTurn, toTurn, fromTs: fromTs ?? undefined, toTs: toTs ?? undefined };
}

function prunedCallIdsOf(details: JsonRecord): string[] | undefined {
  const refs = details.toolCallRefs;
  if (!Array.isArray(refs)) return undefined;
  const callIds = refs.flatMap((ref) => (isJsonRecord(ref) && typeof ref.toolCallId === "string" ? [ref.toolCallId] : []));
  return callIds.length === refs.length ? callIds : undefined;
}

/** A custom message's content: a string or a list of text parts. */
function contentText(content: Json | undefined): string | undefined {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return undefined;
  const texts = content.flatMap((part) => (isJsonRecord(part) && typeof part.text === "string" ? [part.text] : []));
  return texts.join("");
}

function isOptionalNumber(value: Json | undefined): value is number | null | undefined {
  return value === undefined || value === null || typeof value === "number";
}

function isJsonRecord(value: Json | undefined): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
