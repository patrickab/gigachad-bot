import { describe, expect, test } from "bun:test";
import type { HarnessId } from "harness-bridge";
import { toTranscriptItems, type T3TurnItem } from "../../src/t3/transcriptItems";

const userMessage = (attachments: unknown[]): T3TurnItem =>
  ({
    id: "item-1",
    threadId: "thread-1",
    runId: "run-1",
    type: "user_message",
    status: "completed",
    title: null,
    nativeItemRef: null,
    startedAt: null,
    updatedAt: "2026-01-01T00:00:00.000Z",
    text: "look at this",
    attachments,
  }) as T3TurnItem;

describe("user message images", () => {
  test("image attachments become image parts after the text, other attachments are left out", () => {
    const [item] = toTranscriptItems(
      userMessage([
        { type: "image", id: "att-1", mimeType: "image/png", name: "a.png", sizeBytes: 3 },
        { type: "file", id: "att-2", mimeType: "text/plain", name: "b.txt", sizeBytes: 3 },
      ]),
      "pi-bare" as HarnessId,
      [],
      [],
    );
    expect(item?.type === "user" ? (item.content as unknown[]) : null).toEqual([
      { type: "text", text: "look at this" },
      { type: "image", image: { id: "att-1", mimeType: "image/png" } },
    ]);
  });
});
