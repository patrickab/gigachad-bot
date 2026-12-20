// Context folds and prunes on the t3 fork (capabilities `contextFold`, `contextPrune`): Pi's fold and prune records
// as `context_folded` and `context_pruned` transcript items. Pure: `transcriptItems.ts` calls it per fork item.
// - The records are pi-context-prune's custom messages, which the fork stores as `dynamic_tool` items named
//   `pi.custom/context-fold` / `pi.custom/context-prune-summary` (input `{ content }`, output `{ details, display }`)
// - Prune: one `context_pruned` item (id = the record's id), `callIds` from `details.toolCallRefs[].toolCallId`
//   (Pi's tool call ids, which the adapter uses as `callId`), summary = the message content. Its details hold no
//   character counts, so `freedTokens` is estimated from the outputs of the pruned calls' `tool_result` items before
//   it minus the summary; null when one of those results is not among them
// - Fold: one `context_folded` item per fold of `details.folds` (an older record is one fold itself); the first takes
//   the record's id, the n-th (n > 0) `<id>#fold-<n>`. Pi names a fold's range by turn numbers (its user messages
//   on the branch, 1-based) and the times its first and last user messages were received. Resolution counts the
//   user items before the record: `from` is the id of the user item opening `fromTurn`, `to` the id of the item
//   before the user item after `toTurn`, else the record's id. A fold time must fall at or after its counted user
//   item and before the next user item; a fold without times is matched by counting alone
// - Trap: Pi counts its own branch, the fork's transcript need not match it (a rewind, an import, a lost steer).
//   Any fold that does not resolve, or malformed range details, leave the whole record unmapped: the caller keeps it
//   a tool_call + tool_result, never a wrong range
// - A fold's detail (title, ledger, freed tokens from `beforeChars` / `afterChars`, children) is optional: a
//   malformed detail field is dropped on its own and never unmaps the record
//   - Ledger: entry texts without those superseded by any fold of the same record or of an earlier fold record
//   - Children: Pi fold ids looked up among the earlier folds of the record and of the earlier fold records, nested
//     with their own detail; one whose own item did not resolve (or is unknown) is left out. The covering record's
//     superseded entries are left out of the children's ledgers too
//   - Earlier items are never changed: each item is mapped once from the records before it
// - Freed tokens counted from characters are `ceil(characters / 4)` (`CHARACTERS_PER_TOKEN`, also used by `contextBreakdown.ts`) and marked
//   `freedTokensEstimated`
// Works with `transcriptItems.ts` (calls `contextEditItems`), `transcript.ts` and `events.ts` (gather the earlier
// items and fold records), and `engine.ts`, which assembles the engine's and each harness's capabilities from
// `CAPABILITIES` / `UNPROVEN_CAPABILITIES_BY_HARNESS`.
import type { Capability, ContextFold, Json, TranscriptItem, TurnId } from "harness-bridge";

import type { UnprovenCapabilitiesByHarness } from "./turnControl";

/** Rule of thumb converting characters to estimated tokens; here, not in `contextBreakdown.ts`, to keep the modules acyclic. */
export const CHARACTERS_PER_TOKEN = 4;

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

type LedgerEntry = { id: string; text: string };
type FoldRange = { from: string; to: string };
type FreedTokens = { freedTokens: number | null; freedTokensEstimated?: true };

/** A fold as Pi records it; every field after `summary` is optional detail, `[]` where absent. */
type Fold = FoldSpan & {
  summary: string;
  piId?: string;
  title?: string;
  ledger?: LedgerEntry[];
  supersededEntryIds: string[];
  childPiIds: string[];
  beforeChars?: number;
  afterChars?: number;
};

/** A fold of the session up to the one being mapped, with the item id it maps to. */
type KnownFold = { fold: Fold; itemId: string };

/** What a fold's detail is read against: the session's folds in order, their resolved ranges, superseded entries. */
type FoldLineage = {
  folds: readonly KnownFold[];
  rangesByItemId: ReadonlyMap<string, FoldRange>;
  supersededEntryIds: ReadonlySet<string>;
};

type JsonRecord = { [key: string]: Json };

export function isContextEditRecord(toolName: string | null): boolean {
  return isFoldRecord(toolName) || toolName === PRUNE_RECORD_TOOL_NAME;
}

/** Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). */
export function isFoldRecord(toolName: string | null): boolean {
  return toolName === FOLD_RECORD_TOOL_NAME;
}

/**
 * The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve.
 * `precedingItems`: the session's transcript items before the record, oldest first.
 * `earlierFoldRecords`: the session's completed fold records before it, oldest first.
 */
export function contextEditItems(
  record: ContextEditRecord,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] | undefined {
  const summary = contentText(record.content);
  if (summary === undefined || !isJsonRecord(record.details)) return undefined;
  if (record.toolName === PRUNE_RECORD_TOOL_NAME) {
    const callIds = prunedCallIdsOf(record.details);
    if (callIds === undefined) return undefined;
    const freed = prunedFreedTokens(callIds, summary, precedingItems);
    return [{ ...record.header, type: "context_pruned", callIds, summary, ...freed }];
  }
  return foldItems(record, record.details, precedingItems, earlierFoldRecords);
}

function foldItems(
  record: ContextEditRecord,
  details: JsonRecord,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] | undefined {
  const folds = foldsOf(details);
  if (folds === undefined) return undefined;
  const recordId = record.header.id;
  const ranges = folds.map((fold) => resolveFoldRange(fold, precedingItems, recordId));
  if (ranges.some((range) => range === undefined)) return undefined;

  const ownFolds = folds.map((fold, index) => ({ fold, itemId: foldItemId(recordId, index) }));
  const lineage = foldLineage(ownFolds, ranges as FoldRange[], precedingItems, earlierFoldRecords);
  const firstOwnPosition = lineage.folds.length - ownFolds.length;
  return ownFolds.map(({ fold, itemId }, index) => {
    const contextFold = contextFoldOf(fold, ranges[index]!, firstOwnPosition + index, lineage);
    return { ...record.header, id: itemId, type: "context_folded", ...contextFold };
  });
}

/** The session's folds up to and including the record's own, read from the earlier records and the earlier items. */
function foldLineage(
  ownFolds: readonly KnownFold[],
  ownRanges: readonly FoldRange[],
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): FoldLineage {
  const earlierFolds = earlierFoldRecords.flatMap((earlierRecord): KnownFold[] => {
    const details = earlierRecord.details;
    const folds = isJsonRecord(details) ? foldsOf(details) : undefined;
    return (folds ?? []).map((fold, index) => ({ fold, itemId: foldItemId(earlierRecord.header.id, index) }));
  });
  const folds = [...earlierFolds, ...ownFolds];

  const rangesByItemId = new Map<string, FoldRange>();
  for (const item of precedingItems) {
    if (item.type === "context_folded") rangesByItemId.set(item.id, { from: item.from, to: item.to });
  }
  for (const [index, { itemId }] of ownFolds.entries()) rangesByItemId.set(itemId, ownRanges[index]!);

  const supersededEntryIds = new Set(folds.flatMap((known) => known.fold.supersededEntryIds));
  return { folds, rangesByItemId, supersededEntryIds };
}

/** The fold at `position` of the lineage, with its children among the folds before it. */
function contextFoldOf(fold: Fold, range: FoldRange, position: number, lineage: FoldLineage): ContextFold {
  const ledger = fold.ledger
    ?.filter((entry) => !lineage.supersededEntryIds.has(entry.id))
    .map((entry) => entry.text);
  const children = childFoldsOf(fold, position, lineage);
  return {
    ...range,
    summary: fold.summary,
    ...foldFreedTokens(fold),
    ...(fold.title === undefined ? {} : { title: fold.title }),
    ...(ledger === undefined || ledger.length === 0 ? {} : { ledger }),
    ...(children.length === 0 ? {} : { children }),
  };
}

function childFoldsOf(fold: Fold, position: number, lineage: FoldLineage): ContextFold[] {
  return fold.childPiIds.flatMap((childPiId) => {
    const childPosition = lineage.folds.findLastIndex(
      (known, index) => index < position && known.fold.piId === childPiId,
    );
    if (childPosition === -1) return [];
    const child = lineage.folds[childPosition]!;
    const childRange = lineage.rangesByItemId.get(child.itemId);
    return childRange === undefined ? [] : [contextFoldOf(child.fold, childRange, childPosition, lineage)];
  });
}

function foldFreedTokens(fold: Fold): FreedTokens {
  if (fold.beforeChars === undefined || fold.afterChars === undefined) return { freedTokens: null };
  return estimatedFreedTokens(fold.beforeChars - fold.afterChars);
}

/** The pruned calls' result outputs minus the summary; unknown when a result is not among the earlier items. */
function prunedFreedTokens(
  callIds: readonly string[],
  summary: string,
  precedingItems: readonly TranscriptItem[],
): FreedTokens {
  let prunedCharacters = 0;
  for (const callId of callIds) {
    const result = precedingItems.find((item) => item.type === "tool_result" && item.callId === callId);
    if (result?.type !== "tool_result") return { freedTokens: null };
    prunedCharacters += result.output.length;
  }
  return estimatedFreedTokens(prunedCharacters - summary.length);
}

function estimatedFreedTokens(freedCharacters: number): FreedTokens {
  const freedTokens = Math.ceil(Math.max(0, freedCharacters) / CHARACTERS_PER_TOKEN);
  return { freedTokens, freedTokensEstimated: true };
}

function foldItemId(recordId: string, index: number): string {
  return index === 0 ? recordId : `${recordId}${FOLD_ID_INFIX}${index}`;
}

/**
 * The transcript item ids a fold spans, counted by user items; `undefined` when the turns are not among them or a
 * fold time does not fall into its counted turn.
 */
export function resolveFoldRange(
  fold: FoldSpan,
  precedingItems: readonly TranscriptItem[],
  recordItemId: string,
): FoldRange | undefined {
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
  return {
    summary,
    fromTurn,
    toTurn,
    fromTs: fromTs ?? undefined,
    toTs: toTs ?? undefined,
    piId: stringOf(candidate.id),
    title: stringOf(candidate.title),
    ledger: ledgerOf(candidate.ledger),
    supersededEntryIds: stringsOf(candidate.supersedes),
    childPiIds: stringsOf(candidate.children),
    beforeChars: numberOf(candidate.beforeChars),
    afterChars: numberOf(candidate.afterChars),
  };
}

/** The well-formed entries of a ledger; `undefined` when there is no ledger list. */
function ledgerOf(value: Json | undefined): LedgerEntry[] | undefined {
  if (!Array.isArray(value)) return undefined;
  return value.flatMap((entry) =>
    isJsonRecord(entry) && typeof entry.id === "string" && typeof entry.text === "string"
      ? [{ id: entry.id, text: entry.text }]
      : [],
  );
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

function stringOf(value: Json | undefined): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function numberOf(value: Json | undefined): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

/** The strings of a list; `[]` when it is no list. */
function stringsOf(value: Json | undefined): string[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((entry) => (typeof entry === "string" ? [entry] : []));
}

function isOptionalNumber(value: Json | undefined): value is number | null | undefined {
  return value === undefined || value === null || typeof value === "number";
}

function isJsonRecord(value: Json | undefined): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
