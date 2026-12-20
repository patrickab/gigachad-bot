// Pi fold records resolved against a session's transcript items (`contextEditItems`): the range by counted user items
// and their times, and the records that stay unresolved.
import { expect, test } from "bun:test";
import type { Json, TranscriptItem, TurnId } from "harness-bridge";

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

function foldRecord(details: Json) {
  return { header: { id: RECORD_ID, turn: TURN, at: itemAt(3) }, toolName: "pi.custom/context-fold", content: "[folded]", details };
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
  const items = contextEditItems(foldRecord(details), SESSION_ITEMS);

  const resolvedRanges = items?.map((item) => (item.type === "context_folded" ? { from: item.from, to: item.to } : item));
  expect(resolvedRanges).toEqual(ranges);
});
