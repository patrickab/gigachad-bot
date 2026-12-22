import { describe, expect, test } from "bun:test";
import type { HarnessId } from "harness-bridge";
import { toTranscriptItems, type T3TurnItem } from "../../src/t3/transcriptItems";

const toolItem = (output: unknown): T3TurnItem =>
  ({
    id: "item-1",
    threadId: "thread-1",
    runId: "run-1",
    type: "dynamic_tool",
    status: "completed",
    title: "terminal",
    nativeItemRef: { driver: "pi", nativeId: "call-1", strength: "strong" },
    startedAt: null,
    updatedAt: "2026-01-01T00:00:00.000Z",
    toolName: "mcp__gigachad__terminal",
    input: { op: "logs" },
    output,
  }) as unknown as T3TurnItem;

const resultOutput = (output: unknown) => {
  const result = toTranscriptItems(toolItem(output), "pi-bare" as HarnessId, [], []).find((item) => item.type === "tool_result");
  return result?.type === "tool_result" ? result.output : undefined;
};

describe("tool result output", () => {
  test("Pi's { content, details } result shows its text blocks, not the JSON", () => {
    const output = { content: [{ type: "text", text: "line 1" }, { type: "image", data: "x", mimeType: "image/png" }, { type: "text", text: "line 2" }], details: { tool: "terminal" } };
    expect(resultOutput(output)).toBe("line 1\nline 2");
  });

  test("a bare content block list stays text", () => {
    expect(resultOutput([{ type: "text", text: "done" }])).toBe("done");
  });

  test("Claude's block list with an image shows its text only, never the base64", () => {
    const output = [
      { type: "text", text: "screenshot (level medium): 800x500 JPEG" },
      { type: "image", source: { type: "base64", media_type: "image/jpeg", data: "/9j/4AAQ" } },
    ];
    expect(resultOutput(output)).toBe("screenshot (level medium): 800x500 JPEG");
  });

  test("a record without text blocks stays JSON", () => {
    expect(resultOutput({ content: [], value: 1 })).toBe('{"content":[],"value":1}');
  });
});
