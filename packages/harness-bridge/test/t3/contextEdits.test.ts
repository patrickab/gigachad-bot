// Pi fold and prune records mapped against a session's transcript items and earlier fold records
// (`contextEditItems`): the fold range by counted user items and their times, the records that stay unresolved, and
// the detail fields (title, ledger, children, estimated freed tokens) of folds and prunes.
import { expect, test } from "bun:test";
import type { ContextFold, Json, TranscriptItem, TurnId } from "harness-bridge";

import { contextEditItems } from "../../src/t3/contextEdits";

const TURN = "turn" as TurnId;
const SESSION_START_MS = Date.parse("2025-01-01T00:00:00.000Z");
const TURN_SPACING_MS = 1_000;
const RECEIPT_DELAY_MS = 10;
const RECORD_ID = "fold-record";

/** When the harness received turn `turn`'s prompt (1-based), just after its user item. */
const receivedAt = (turn: number) => SESSION_START_MS + (turn - 1) * TURN_SPACING_MS + RECEIPT_DELAY_MS;
const itemAt = (turn: number) => new Date(SESSION_START_MS + (turn - 1) * TURN_SPACING_MS).toISOString();

/** Three turns: a reply, a tool call with its result, a reply. */
const SESSION_ITEMS: TranscriptItem[] = [
  { id: "user-1", turn: TURN, at: itemAt(1), type: "user", content: [{ type: "text", text: "one" }] },
  { id: "reply-1", turn: TURN, at: itemAt(1), type: "assistant", text: "1" },
  { id: "user-2", turn: TURN, at: itemAt(2), type: "user", content: [{ type: "text", text: "two" }] },
  { id: "call-2", turn: TURN, at: itemAt(2), type: "tool_call", callId: "c", name: "lookup", input: {} },
  { id: "call-2#result", turn: TURN, at: itemAt(2), type: "tool_result", callId: "c", output: "", isError: false },
  { id: "user-3", turn: TURN, at: itemAt(3), type: "user", content: [{ type: "text", text: "three" }] },
  { id: "reply-3", turn: TURN, at: itemAt(3), type: "assistant", text: "3" },
];

/** A fold of turns `fromTurn`..`toTurn` with the times the harness received them. */
function timedFold(fromTurn: number, toTurn: number): { [key: string]: Json } {
  return { summary: `${fromTurn}-${toTurn}`, fromTurn, toTurn, fromTs: receivedAt(fromTurn), toTs: receivedAt(toTurn) };
}

function foldRecord(details: Json, id = RECORD_ID) {
  return { header: { id, turn: TURN, at: itemAt(3) }, toolName: "pi.custom/context-fold", content: "[folded]", details };
}

const RESOLUTION_CASES: { name: string; details: Json; ranges: { from: string; to: string }[] | undefined }[] = [
  { name: "normal session", details: { folds: [timedFold(1, 2)] }, ranges: [{ from: "user-1", to: "call-2#result" }] },
  { name: "fold up to the last turn", details: { folds: [timedFold(2, 3)] }, ranges: [{ from: "user-2", to: RECORD_ID }] },
  {
    name: "two folds of one record",
    details: { folds: [timedFold(1, 1), timedFold(2, 3)] },
    ranges: [
      { from: "user-1", to: "reply-1" },
      { from: "user-2", to: RECORD_ID },
    ],
  },
  { name: "an older record holding one fold itself", details: timedFold(1, 1), ranges: [{ from: "user-1", to: "reply-1" }] },
  { name: "turn index beyond the user items", details: { folds: [timedFold(2, 4)] }, ranges: undefined },
  { name: "one of two folds unresolved", details: { folds: [timedFold(1, 1), timedFold(3, 4)] }, ranges: undefined },
  {
    name: "time before its counted user item",
    details: { folds: [{ ...timedFold(1, 2), fromTs: receivedAt(1) - TURN_SPACING_MS }] },
    ranges: undefined,
  },
  {
    name: "time of a later turn than counted (a turn missing from the transcript)",
    details: { folds: [{ ...timedFold(1, 2), toTs: receivedAt(3) }] },
    ranges: undefined,
  },
  {
    name: "missing times, matched by counting",
    details: { folds: [{ summary: "1-2", fromTurn: 1, toTurn: 2 }] },
    ranges: [{ from: "user-1", to: "call-2#result" }],
  },
  { name: "malformed: no folds", details: { folds: [] }, ranges: undefined },
  { name: "malformed: folds not a list", details: { folds: "1-2" }, ranges: undefined },
  { name: "malformed: fold without summary", details: { folds: [{ fromTurn: 1, toTurn: 1 }] }, ranges: undefined },
  { name: "malformed: turn 0", details: { folds: [{ summary: "s", fromTurn: 0, toTurn: 1 }] }, ranges: undefined },
  { name: "malformed: reversed range", details: { folds: [timedFold(2, 1)] }, ranges: undefined },
  { name: "malformed: no details", details: null, ranges: undefined },
];

test.each(RESOLUTION_CASES)("fold range: $name", ({ details, ranges }) => {
  const items = contextEditItems(foldRecord(details), SESSION_ITEMS, []);

  const resolvedRanges = items?.map((item) => (item.type === "context_folded" ? { from: item.from, to: item.to } : item));
  expect(resolvedRanges).toEqual(ranges);
});

test("an old-shape fold record maps without detail fields", () => {
  const items = contextEditItems(foldRecord({ folds: [timedFold(1, 2)] }), SESSION_ITEMS, []);

  expect(items).toEqual([
    { id: RECORD_ID, turn: TURN, at: itemAt(3), type: "context_folded", from: "user-1", to: "call-2#result", summary: "1-2", freedTokens: null },
  ]);
});

/** A fold of turns 1..1 with Pi's detail fields. */
function detailedFold(detail: { [key: string]: Json }): { [key: string]: Json } {
  return { ...timedFold(1, 1), ...detail };
}

type FoldDetail = Omit<ContextFold, "from" | "to" | "summary">;
type FreedTokens = Pick<ContextFold, "freedTokens" | "freedTokensEstimated">;

const FOLDED_DETAIL_CASES: { name: string; fold: { [key: string]: Json }; detail: FoldDetail }[] = [
  {
    name: "title and freed tokens from before/after characters, rounded up",
    fold: detailedFold({ id: "f1", title: "Setup", beforeChars: 109, afterChars: 100 }),
    detail: { title: "Setup", freedTokens: 3, freedTokensEstimated: true },
  },
  {
    name: "more characters after than before frees nothing",
    fold: detailedFold({ beforeChars: 10, afterChars: 50 }),
    detail: { freedTokens: 0, freedTokensEstimated: true },
  },
  { name: "freed tokens unknown without after characters", fold: detailedFold({ beforeChars: 10 }), detail: { freedTokens: null } },
  {
    name: "ledger without the entries its own record supersedes",
    fold: detailedFold({
      ledger: [
        { id: "a", text: "keep a" },
        { id: "b", text: "drop b" },
        { id: "c", text: "keep c" },
      ],
      supersedes: ["b"],
    }),
    detail: { ledger: ["keep a", "keep c"], freedTokens: null },
  },
  {
    name: "malformed detail fields dropped one by one",
    fold: detailedFold({ title: 7, ledger: [{ id: "a", text: "kept" }, { text: "no id" }], supersedes: "a", beforeChars: "9", afterChars: 1 }),
    detail: { ledger: ["kept"], freedTokens: null },
  },
];

test.each(FOLDED_DETAIL_CASES)("fold detail: $name", ({ fold, detail }) => {
  const [item] = contextEditItems(foldRecord({ folds: [fold] }), SESSION_ITEMS, []) ?? [];

  const { id, turn, at, type, from, to, summary, ...readDetail } = item as Extract<TranscriptItem, { type: "context_folded" }>;
  expect({ type, from, to }).toEqual({ type: "context_folded", from: "user-1", to: "reply-1" });
  expect(readDetail).toEqual(detail);
});

test("a fold's ledger leaves out entries an earlier fold record supersedes", () => {
  const earlier = foldRecord({ folds: [{ ...timedFold(1, 1), id: "f1", supersedes: ["old"] }] }, "earlier");
  const later = foldRecord({
    folds: [{ ...timedFold(2, 2), id: "f2", ledger: [{ id: "old", text: "old" }, { id: "new", text: "new" }] }],
  });

  const [item] = contextEditItems(later, SESSION_ITEMS, [earlier]) ?? [];

  expect(item).toMatchObject({ type: "context_folded", ledger: ["new"] });
});

test("an epoch nests its children from earlier records and its own, leaving out unknown ids and superseded entries", () => {
  const firstFold = {
    ...timedFold(1, 1),
    id: "f1",
    title: "one",
    ledger: [{ id: "f1-L1", text: "stays" }, { id: "f1-L2", text: "superseded by the epoch" }],
  };
  const earlierRecord = foldRecord({ folds: [firstFold] }, "earlier");
  const earlierItems = contextEditItems(earlierRecord, SESSION_ITEMS, []) ?? [];
  const secondFold = { ...timedFold(2, 2), id: "f2", beforeChars: 8, afterChars: 0 };
  const epoch = {
    ...timedFold(1, 3),
    id: "f3",
    title: "epoch",
    children: ["f1", "unknown", "f2"],
    ledger: firstFold.ledger,
    supersedes: ["f1-L2"],
  };

  const items = contextEditItems(foldRecord({ folds: [secondFold, epoch] }), [...SESSION_ITEMS, ...earlierItems], [earlierRecord]);

  const epochItem = items?.find((item) => item.id === `${RECORD_ID}#fold-1`);
  expect(epochItem).toMatchObject({
    type: "context_folded",
    title: "epoch",
    ledger: ["stays"],
    children: [
      { from: "user-1", to: "reply-1", summary: "1-1", title: "one", ledger: ["stays"], freedTokens: null },
      { from: "user-2", to: "call-2#result", summary: "2-2", freedTokens: 2, freedTokensEstimated: true },
    ],
  });
  expect(earlierItems[0]).toMatchObject({ ledger: ["stays", "superseded by the epoch"] });
});

test("a child whose own fold record did not resolve is left out", () => {
  const unresolvedRecord = foldRecord({ folds: [{ ...timedFold(2, 4), id: "f1" }] }, "unresolved");
  const epoch = foldRecord({ folds: [{ ...timedFold(1, 3), id: "f2", children: ["f1"] }] });

  const [item] = contextEditItems(epoch, SESSION_ITEMS, [unresolvedRecord]) ?? [];

  expect(item?.type === "context_folded" ? item.children : "not folded").toBeUndefined();
});

function pruneRecord(callIds: string[], summary: string) {
  const toolCallRefs = callIds.map((toolCallId) => ({ toolCallId }));
  const header = { id: "prune-record", turn: TURN, at: itemAt(3) };
  return { header, toolName: "pi.custom/context-prune-summary", content: summary, details: { toolCallRefs } };
}

const PRUNED_OUTPUT_ITEMS: TranscriptItem[] = [
  { id: "r1", turn: TURN, at: itemAt(1), type: "tool_result", callId: "c1", output: "x".repeat(30), isError: false },
  { id: "r2", turn: TURN, at: itemAt(1), type: "tool_result", callId: "c2", output: "y".repeat(13), isError: false },
];

const PRUNE_CASES: { name: string; callIds: string[]; summary: string; freed: FreedTokens }[] = [
  {
    name: "outputs minus the summary, rounded up",
    callIds: ["c1", "c2"],
    summary: "four",
    freed: { freedTokens: 10, freedTokensEstimated: true },
  },
  { name: "a summary longer than the outputs frees nothing", callIds: ["c2"], summary: "z".repeat(20), freed: { freedTokens: 0, freedTokensEstimated: true } },
  { name: "unknown when a pruned result is missing", callIds: ["c1", "missing"], summary: "four", freed: { freedTokens: null } },
];

test.each(PRUNE_CASES)("prune freed tokens: $name", ({ callIds, summary, freed }) => {
  const [item] = contextEditItems(pruneRecord(callIds, summary), PRUNED_OUTPUT_ITEMS, []) ?? [];

  const { id, turn, at, ...pruned } = item as TranscriptItem;
  expect(pruned).toEqual({ type: "context_pruned", callIds, summary, ...freed });
});
