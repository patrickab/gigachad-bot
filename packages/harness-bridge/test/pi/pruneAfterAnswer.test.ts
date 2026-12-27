// A turn whose answer pi-context-prune followed with a step that only prunes, on the entries Pi stores for it.
import { expect, test } from "bun:test";

import type { SessionId } from "harness-bridge";

import type { PiEntry } from "../../src/pi/sessionFile";
import { outputRequestPrompt } from "../../src/pi/structuredOutput";
import { readConversation, STEER_MARK_TYPE, STEP_STOP_TYPE } from "../../src/pi/transcriptItems";

const usage = { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2 };
const message = (id: string, fields: object) =>
  ({ type: "message", id, parentId: null, timestamp: "2026-01-01T10:00:00.000Z", message: { timestamp: 1, ...fields } }) as unknown as PiEntry;
const assistant = (id: string, stopReason: string, content: object[]) =>
  message(id, { role: "assistant", provider: "p", model: "m", stopReason, usage, content });
const pruneCall = [{ type: "toolCall", id: "call", name: "context_prune", arguments: {} }];
const note = { type: "custom_message", customType: "context-prune-note", content: "prune", display: false, id: "n", parentId: null, timestamp: "2026-01-01T10:00:00.000Z" } as unknown as PiEntry;
const prompt = message("u", { role: "user", content: [{ type: "text", text: "hi" }] });
const answer = assistant("a", "stop", [{ type: "text", text: "the answer" }]);

const resultsOf = (...entries: PiEntry[]) => readConversation("s" as SessionId, entries).turns().map((turn) => turn.result?.status);

test("a turn stays completed by its answer while and after the step that prunes", () => {
  const pruned = message("r", { role: "toolResult", toolCallId: "call", toolName: "context_prune", content: [], isError: false });
  expect(resultsOf(prompt, answer, note)).toEqual(["completed"]);
  expect(resultsOf(prompt, answer, note, assistant("p", "toolUse", pruneCall), pruned)).toEqual(["completed"]);
  expect(resultsOf(prompt, answer, note, assistant("p", "aborted", []))).toEqual(["completed"]);
});

test("a tool call after an answer without that note leaves the turn open", () => {
  expect(resultsOf(prompt, answer, assistant("p", "toolUse", pruneCall))).toEqual([undefined]);
});

const injected = {
  type: "custom_message", customType: "harness-bridge.injected-context", content: "done", display: true, id: "i", parentId: null, timestamp: "2026-01-01T10:00:00.000Z",
  details: { turn: "u", text: "done", summary: "done", outcome: "success", source: { kind: "process", name: "build" }, react: true },
} as unknown as PiEntry;
const pruned = message("r", { role: "toolResult", toolCallId: "call", toolName: "context_prune", content: [], isError: false });
const pruneStep = [assistant("p", "toolUse", pruneCall), pruned];

test("new work after the note decides the turn's end again: injected context once answered, a user's steer at once", () => {
  expect(resultsOf(prompt, answer, note, ...pruneStep, injected)).toEqual(["completed"]);
  expect(resultsOf(prompt, answer, note, ...pruneStep, injected, assistant("e", "error", []))).toEqual(["failed"]);
  expect(resultsOf(prompt, answer, note, ...pruneStep, injected, assistant("x", "aborted", []))).toEqual(["interrupted"]);
  expect(resultsOf(prompt, answer, note, ...pruneStep, injected, assistant("t", "toolUse", pruneCall))).toEqual([undefined]);

  const steerMark = { type: "custom", customType: STEER_MARK_TYPE, id: "m", parentId: null, timestamp: "2026-01-01T10:00:00.000Z", data: { turn: "u", timestamp: 2 } } as unknown as PiEntry;
  const steer = message("s", { role: "user", timestamp: 2, content: [{ type: "text", text: "also this" }] });
  expect(resultsOf(prompt, answer, note, steerMark, steer)).toEqual([undefined]);
});

test("a turn's structured output is its answer, not what the prune step says, and a step stopped there keeps it", () => {
  const schema = { type: "object", properties: { v: { type: "number" } }, required: ["v"] };
  const asked = message("u", { role: "user", content: [{ type: "text", text: outputRequestPrompt("hi", schema) }] });
  const answered = (id: string, v: number) => assistant(id, "stop", [{ type: "text", text: JSON.stringify({ v }) }]);
  const stray = assistant("s", "stop", [{ type: "text", text: "All tidy now." }]);
  const stop = { type: "custom", customType: STEP_STOP_TYPE, id: "z", parentId: null, timestamp: "2026-01-01T10:00:00.000Z", data: { turn: "u" } } as unknown as PiEntry;
  const outputOf = (...entries: PiEntry[]) => readConversation("s" as SessionId, entries).turns()[0].result;

  expect(outputOf(asked, answered("a", 1), note, stray)).toMatchObject({ status: "completed", output: { v: 1 } });
  expect(outputOf(asked, answered("a", 1), note, ...pruneStep, stop)).toMatchObject({ status: "completed", output: { v: 1 } });
  expect(outputOf(asked, answered("a", 1), note, ...pruneStep, stop, injected)).toMatchObject({ status: "completed", output: { v: 1 } });
  expect(outputOf(asked, answered("a", 1), note, ...pruneStep, injected, answered("b", 2), note)).toMatchObject({ status: "completed", output: { v: 2 } });
});
