// Context folds and prunes of a Pi session (capabilities `contextFold`, `contextPrune`): pi-context-prune's fold and
// prune records as `context_folded` and `context_pruned` transcript items. Pure: `transcriptItems.ts` calls it per
// record.
// - The records are custom messages (`custom_message` entries) of `customType` `context-fold` /
//   `context-prune-summary`; content = the summary, `details` = Pi's record
// - Prune: one `context_pruned` item (id = the record's id), `callIds` from `details.toolCallRefs[].toolCallId`,
//   summary = the message content without the extension's wrapper. Its details hold no character counts, so
//   `freedTokens` is estimated from the outputs of the pruned calls' `tool_result` items before it minus the whole
//   message content, which the model still gets; null when one of those results is
//   not among them. A call id with several results counts the latest one; results are searched from the end, as
//   pruned calls lie shortly before their record
// - Fold: one `context_folded` item per fold of `details.folds` (an older record is one fold itself); the first takes
//   the record's id, the n-th (n > 0) `<id>#fold-<n>`. Pi names a fold's range by turn numbers (its user messages
//   on the branch, 1-based) and the times its first and last user messages were received. Resolution counts the
//   user items before the record: `from` is the id of the user item opening `fromTurn`, `to` the id of the item
//   before the user item after `toTurn`, else the record's id. A fold time must fall at or after its counted user
//   item and before the next user item; a fold without times is matched by counting alone
// - Any fold that does not resolve, or malformed range details, leave the whole record unmapped (`undefined`),
//   never a wrong range
// - A fold's detail (title, ledger, freed tokens from `beforeChars` / `afterChars`, children) is optional: a
//   malformed detail field is dropped on its own and never unmaps the record
//   - Ledger: entry texts without those superseded by any fold of the same record or of an earlier fold record
//   - Children: Pi fold ids looked up among the earlier folds of the record and of the earlier fold records, nested
//     with their own detail; one whose own item did not resolve (or is unknown) is left out. The covering record's
//     superseded entries are left out of the children's ledgers too
//   - Earlier items are never changed: each item is mapped once from the records before it
// - Freed tokens counted from characters are `ceil(characters / 4)` and marked `freedTokensEstimated`
// Works with `transcriptItems.ts`, which gathers the earlier items and fold records.
import type { ContextFold, Json, TranscriptItem, TurnId } from "harness-bridge";

import { CHARACTERS_PER_TOKEN } from "../contextBreakdown";
import { isPlainObject } from "../values";

const FOLD_RECORD_TYPE = "context-fold";
const PRUNE_RECORD_TYPE = "context-prune-summary";
const FOLD_ID_INFIX = "#fold-";
const PRUNE_TAGS = /<\/?context-prune-summary>/g;
const PRUNE_RANGE_HEADER = /^\s*\[pruned [^\]]*\]\s*\n?/;
const PRUNE_REFS_FOOTER = /\n-{3,}\n\*\*Summarized tool refs\*\*[\s\S]*$/;

/** A fold or prune record: the custom message's content and details, with the header its items take. */
export type ContextEditRecord = {
  header: { id: string; turn: TurnId; at: string };
  customType: string;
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

export function isContextEditRecord(customType: string): boolean {
  return isFoldRecord(customType) || customType === PRUNE_RECORD_TYPE;
}

/** Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). */
export function isFoldRecord(customType: string): boolean {
  return customType === FOLD_RECORD_TYPE;
}

/**
 * The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve.
 * `precedingItems`: the session's transcript items before the record, oldest first.
 * `earlierFoldRecords`: the session's fold records before it, oldest first.
 */
export function contextEditItems(
  record: ContextEditRecord,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] | undefined {
  const content = contentText(record.content);
  if (content === undefined || !isPlainObject(record.details)) return undefined;
  if (record.customType === PRUNE_RECORD_TYPE) {
    const callIds = prunedCallIdsOf(record.details);
    if (callIds === undefined) return undefined;
    const freed = prunedFreedTokens(callIds, content, precedingItems);
    return [{ ...record.header, type: "context_pruned", callIds, summary: pruneSummaryText(content), ...freed }];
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
    const folds = isPlainObject(details) ? foldsOf(details) : undefined;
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

/** The summary without pi-context-prune's tag, range header and refs footer. */
function pruneSummaryText(content: string): string {
  const untagged = content.replace(PRUNE_TAGS, "").trim();
  return untagged.replace(PRUNE_RANGE_HEADER, "").replace(PRUNE_REFS_FOOTER, "").trim();
}

/** The pruned calls' result outputs minus the kept content; unknown when a result is not among the earlier items. */
function prunedFreedTokens(
  callIds: readonly string[],
  keptContent: string,
  precedingItems: readonly TranscriptItem[],
): FreedTokens {
  let prunedCharacters = 0;
  for (const callId of callIds) {
    const result = precedingItems.findLast((item) => item.type === "tool_result" && item.callId === callId);
    if (result?.type !== "tool_result") return { freedTokens: null };
    prunedCharacters += result.output.length;
  }
  return estimatedFreedTokens(prunedCharacters - keptContent.length);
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
function resolveFoldRange(
  fold: FoldSpan,
  precedingItems: readonly TranscriptItem[],
  recordItemId: string,
): FoldRange | undefined {
  const userItemIndexes = precedingItems.flatMap((item, index) => (item.type === "user" ? [index] : []));
  const { fromTurn, toTurn } = fold;
  const isCountedRange =
    Number.isInteger(fromTurn) &&
    Number.isInteger(toTurn) &&
    1 <= fromTurn &&
    fromTurn <= toTurn &&
    toTurn <= userItemIndexes.length;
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
  if (!isPlainObject(candidate)) return undefined;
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
    isPlainObject(entry) && typeof entry.id === "string" && typeof entry.text === "string"
      ? [{ id: entry.id, text: entry.text }]
      : [],
  );
}

function prunedCallIdsOf(details: JsonRecord): string[] | undefined {
  const refs = details.toolCallRefs;
  if (!Array.isArray(refs)) return undefined;
  const callIds = refs.flatMap((ref) =>
    isPlainObject(ref) && typeof ref.toolCallId === "string" ? [ref.toolCallId] : [],
  );
  return callIds.length === refs.length ? callIds : undefined;
}

/** A custom message's content: a string or a list of text parts. */
function contentText(content: Json | undefined): string | undefined {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return undefined;
  const texts = content.flatMap((part) => (isPlainObject(part) && typeof part.text === "string" ? [part.text] : []));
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
