// The model requests Pi's session file holds, read as for a session that ran before: a retried attempt Pi omitted
// from the model's context still counts, and a request without reported usage has none.
import { expect, test } from "bun:test";
import type { SessionId } from "harness-bridge";

import type { PiAssistantMessage, PiEntry, PiStopReason } from "../../src/pi/sessionFile";
import { readConversation, TURN_MARKER_TYPE } from "../../src/pi/transcriptItems";

const ASKED_AT = Date.parse("2026-01-01T00:00:00.000Z");
const ENDED_AT = "2026-01-01T00:00:05.000Z";
const NO_USAGE = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 };
const USAGE = {
  input: 10,
  output: 20,
  cacheRead: 30,
  cacheWrite: 40,
  totalTokens: 100,
  cost: { total: 10, input: 1, output: 2, cacheRead: 3, cacheWrite: 4 },
};

function answer(stopReason: PiStopReason, fields: Partial<PiAssistantMessage>): PiEntry {
  const message: PiAssistantMessage = {
    role: "assistant",
    content: [],
    usage: NO_USAGE,
    stopReason,
    provider: "provider",
    model: "model",
    timestamp: ASKED_AT,
    ...fields,
  };
  return { type: "message", id: stopReason, parentId: null, timestamp: ENDED_AT, message };
}

test("a stored turn gives one request per assistant message, retried attempts included", () => {
  const marker: PiEntry = {
    type: "custom",
    id: "marker",
    parentId: null,
    timestamp: ENDED_AT,
    customType: TURN_MARKER_TYPE,
    data: { turn: "turn" },
  };
  const omission: PiEntry = { type: "context_edit", id: "omission", parentId: null, timestamp: ENDED_AT };

  const conversation = readConversation("session" as SessionId, [
    marker,
    answer("error", { errorMessage: "overloaded" }),
    omission,
    answer("length", { usage: USAGE }),
  ]);

  const request = {
    turn: conversation.turns()[0]!.id,
    model: "provider/model",
    startedAt: "2026-01-01T00:00:00.000Z",
    endedAt: ENDED_AT,
    callIds: [],
  };
  expect(conversation.modelRequests as unknown[]).toEqual([
    { ...request, outcome: "failed", error: "overloaded", usage: null, costsUsd: null },
    {
      ...request,
      outcome: "length",
      usage: { inputTokens: 10, outputTokens: 20, cacheReadTokens: 30, cacheWriteTokens: 40, costUsd: 10 },
      costsUsd: { input: 1, output: 2, cacheRead: 3, cacheWrite: 4 },
    },
  ]);
});
