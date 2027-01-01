// Tests the items a turn streams while it runs: merged as a client merges them they equal the stored transcript, and a
// growing text travels as its additions.
import { writeFile } from "node:fs/promises";
import { join } from "node:path";

import { expect, test } from "bun:test";
import type { EngineEvent, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import { EMPTY_AGENT, eventsUntil, isAssistantItemAdded, isLiveEvent, mergedItemsOf } from "../../src/conformance/subject";
import { PREVIEW_INTERVAL_MS } from "../../src/pi/service/liveSession";
import {
  fakePiPrompt,
  holdSteer,
  reasoning,
  streamedText,
  toolCall,
} from "../support/fakePi";
import { usePi } from "../support/quietService";
import { connectFakePi, createFakeSession, pidsMatching, sendText } from "../support/piSessions";

const TURN_TIMEOUT_MS = 30_000;
const STEER_TEXT = "steered in after the first item showed";
const STREAM_PAUSE_MS = 20;
const MANY_DELTAS = 400;
const MANY_DELTAS_PAUSE_MS = 2;
/** Each delta after such a pause is announced by itself. */
const OWN_PREVIEW_PAUSE_MS = PREVIEW_INTERVAL_MS + STREAM_PAUSE_MS;
/** The JSON of an item event around its text. */
const MAX_EVENT_FRAME_CHARS = 700;

const home = usePi();

async function newSession(): Promise<SessionId> {
  return createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
}

function send(session: SessionId, text: string, delivery?: "steer"): Promise<TurnId> {
  return sendText(home.engine, session, text, delivery);
}

function isTurnEnded(event: EngineEvent): boolean {
  return event.type === "turn.ended";
}

test(
  "an assistant message's first item arrives before the message ends, so a held turn is steered after it",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      const turn = await send(session, holdSteer());
      // `holdSteer` ends its first message only on reading a steer: this item comes from a message still streaming.
      const untilFirstItem = await eventsUntil(events, isAssistantItemAdded);
      expect(untilFirstItem.some(isTurnEnded)).toBe(false);

      expect(await send(session, STEER_TEXT, "steer")).toBe(turn);
      expect((await home.engine.awaitTurn(turn)).status).toBe("completed");
      const streamed = [...untilFirstItem, ...(await eventsUntil(events, isTurnEnded))];

      const { items: stored } = await home.engine.transcript(session);
      const steerItem = stored.find((item) => item.type === "user" && item.content.some((part) => part.type === "text" && part.text === STEER_TEXT));
      expect(steerItem?.turn).toBe(turn);
      expect(mergedItemsOf(streamed)).toEqual(stored);
    } finally {
      await events.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "items merged from their events equal the stored transcript, live and replayed from a cursor in the middle of a message",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    const prompt = fakePiPrompt(reasoning("thinking it over"), streamedText(["a reply", " streamed", " in parts"], { pauseMs: OWN_PREVIEW_PAUSE_MS }));
    let streamed: EngineEvent[];
    try {
      await send(session, prompt);
      streamed = await eventsUntil(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await home.engine.transcript(session);
    const assistantItem = stored.find((item) => item.type === "assistant");
    expect(assistantItem).toMatchObject({ text: "a reply streamed in parts" });
    expect(mergedItemsOf(streamed)).toEqual(stored);

    const secondEngine = await connectFakePi(home);
    try {
      const firstAppendIndex = streamed.findIndex((event) => event.type === "item.appended" && event.itemId === assistantItem?.id);
      expect(firstAppendIndex).toBeGreaterThan(0);
      for (const index of [0, firstAppendIndex - 1, firstAppendIndex]) {
        const replayed = await eventsUntil(secondEngine.events({ session }, streamed[index]!.cursor)[Symbol.asyncIterator](), isTurnEnded);
        expect(mergedItemsOf([...streamed.slice(0, index + 1), ...replayed])).toEqual(stored);
      }
    } finally {
      await secondEngine.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a message rebuilt from Pi's deltas shows its text, reasoning and tool call growing with their final ids and at, and its end replaces them",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    const chunks = ["one", " two", " three"];
    const prompt = fakePiPrompt(
      reasoning("weighing it"),
      toolCall({ name: "lookup", input: { query: "x" }, output: "found x" }),
      streamedText(chunks, { pauseMs: OWN_PREVIEW_PAUSE_MS }),
    );
    let streamed: EngineEvent[];
    try {
      await send(session, prompt);
      streamed = await eventsUntil(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await home.engine.transcript(session);
    const reasoningItem = stored.find((item) => item.type === "reasoning")!;
    const toolCallItem = stored.find((item) => item.type === "tool_call")!;
    const answerItem = stored.find((item) => item.type === "assistant")!;
    expect(reasoningItem).toMatchObject({ text: "weighing it" });
    expect(answerItem).toMatchObject({ text: chunks.join("") });
    for (const item of [reasoningItem, toolCallItem, answerItem]) {
      const announced = announcementsOf(streamed, item.id);
      expect(announced.map((announcement) => [announcement.turn, announcement.at])).toEqual(
        announced.map(() => [item.turn, item.at]),
      );
      expect(announced.at(-1)).toEqual(item);
    }
    expect(announcementsOf(streamed, toolCallItem.id)[0]).toMatchObject({ name: "lookup", input: {} });
    expect(itemEventsOf(streamed, answerItem.id).map(shownTextOf)).toEqual([
      ["item.added", "one"],
      ["item.appended", " two"],
      ["item.appended", " three"],
      ["item.updated", "one two three"],
    ]);
    expect(mergedItemsOf(streamed)).toEqual(stored);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a tool call shows its arguments while they stream, and an edit's result carries its patch",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    const input = { path: "a.txt", content: "x".repeat(200) };
    const patch = "--- a.txt\n+++ a.txt\n@@ -1 +1 @@\n-old\n+new\n";
    const inputPauseMs = 2 * PREVIEW_INTERVAL_MS;
    let streamed: EngineEvent[];
    try {
      await send(session, fakePiPrompt(toolCall({ name: "edit", input, output: "Replaced", details: { patch, other: "unread" }, inputPauseMs })));
      streamed = await eventsUntil(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await home.engine.transcript(session);
    const callItem = stored.find((item) => item.type === "tool_call")!;
    const inputs = announcementsOf(streamed, callItem.id).map((item) => (item.type === "tool_call" ? item.input : null));
    const partialContents = inputs.flatMap((shown) => {
      const { path, content } = shown as { path?: string; content?: string };
      return path === "a.txt" && content !== undefined && content.length < input.content.length ? [content] : [];
    });
    expect(partialContents.length).toBeGreaterThan(0);
    expect(inputs.at(-1)).toEqual(input);
    const resultItem = stored.find((item) => item.type === "tool_result")!;
    expect(resultItem).toMatchObject({ output: "Replaced", diff: patch });
    expect(resultItem).not.toHaveProperty("details");
    expect(mergedItemsOf(streamed)).toEqual(stored);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a message of many deltas gives at most one update per preview interval, and its end",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    const chunks = Array.from({ length: MANY_DELTAS }, (_, index) => `chunk ${index} `);
    let streamed: EngineEvent[];
    try {
      await send(session, streamedText(chunks, { pauseMs: MANY_DELTAS_PAUSE_MS }));
      streamed = await eventsUntil(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await home.engine.transcript(session);
    const assistantItem = stored.find((item) => item.type === "assistant")!;
    expect(assistantItem).toMatchObject({ text: chunks.join("") });
    expect(mergedItemsOf(streamed)).toEqual(stored);

    const updateCount = itemEventsOf(streamed, assistantItem.id).length - 1;
    const previewIntervalCount = Math.floor(streamingSpanMs(streamed, assistantItem.id) / PREVIEW_INTERVAL_MS);
    // One per interval, one held back past the last interval's start, and the message's end.
    expect(updateCount).toBeLessThanOrEqual(previewIntervalCount + 2);
    expect(updateCount).toBeLessThan(MANY_DELTAS / 10);
  },
  TURN_TIMEOUT_MS,
);

test(
  "the data of all updates of an answer grows with its length, not with its square",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    const chunks = Array.from({ length: 8 }, (_, index) => String(index).repeat(5_000));
    let streamed: EngineEvent[];
    try {
      await send(session, streamedText(chunks, { pauseMs: OWN_PREVIEW_PAUSE_MS }));
      streamed = await eventsUntil(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await home.engine.transcript(session);
    const answerEvents = itemEventsOf(streamed, stored.find((item) => item.type === "assistant")!.id);
    expect(answerEvents.length).toBeGreaterThan(chunks.length / 2);
    const answerChars = chunks.join("").length;
    const sentChars = answerEvents.reduce((sum, event) => sum + JSON.stringify(event).length, 0);
    // The text once in its steps and once whole at the end
    expect(sentChars).toBeLessThan(2 * answerChars + answerEvents.length * MAX_EVENT_FRAME_CHARS);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a subscription without a cursor in the middle of a message gets its items whole so far, then all that follows",
  async () => {
    const { session, release, events, untilHeld } = await turnHeldInMessage();
    await events.return?.();

    const joined = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      const sentFirst = await eventsUntil(joined, isAssistantItemUpdated("so far"));
      expect(sentFirst.map((event) => event.type)).toEqual(["item.updated", "item.updated"]);
      expect(mergedItemsOf(sentFirst)).toEqual(mergedItemsOf(untilHeld).filter((item) => item.type !== "user"));
      expect(sentFirst.at(-1)!.cursor).toBe(untilHeld.findLast((event) => !isLiveEvent(event))!.cursor);

      await writeFile(release, "");
      const later = await eventsUntil(joined, isTurnEnded);
      expect(later.some((event) => event.type === "item.appended")).toBe(true);
      const { items: stored } = await home.engine.transcript(session);
      expect(mergedItemsOf([...sentFirst, ...later])).toEqual(stored.filter((item) => item.type !== "user"));
    } finally {
      await joined.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test.each([
  ["an interrupt", (session: SessionId) => home.engine.interrupt(session)],
  ["a crash of Pi", killPiOf],
])(
  "after %s in the middle of a message its items come once more whole, and a later subscription gets none of them",
  async (_, endTurn) => {
    const { session, events, untilHeld } = await turnHeldInMessage();
    try {
      await endTurn(session);
      const afterEnd = await eventsUntil(events, isTurnEnded);
      const appendedIds = untilHeld.flatMap((event) => (event.type === "item.appended" ? [event.itemId] : []));
      expect(appendedIds.length).toBeGreaterThan(0);
      for (const id of appendedIds) {
        const shown = mergedItemsOf(untilHeld).find((item) => item.id === id)!;
        expect(announcementsOf(afterEnd, id)).toEqual([shown]);
      }
    } finally {
      await events.return?.();
    }

    const later = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      const turn = await send(session, "go on");
      const seen = await eventsUntil(later, isTurnEnded);
      expect(mergedItemsOf(seen).filter((item) => item.turn !== turn)).toEqual([]);
    } finally {
      await later.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

/** A turn whose message holds a text that grew and one that waits after "so far" until `release` exists. */
async function turnHeldInMessage() {
  const session = await newSession();
  const release = join(home.root, `release-${session}`);
  const events = home.engine.events({ session })[Symbol.asyncIterator]();
  const prompt = fakePiPrompt(
    streamedText(["a first part", " that grew"], { pauseMs: OWN_PREVIEW_PAUSE_MS }),
    streamedText(["so far", " and on"], { pauseMs: OWN_PREVIEW_PAUSE_MS, heldBy: release }),
  );
  await send(session, prompt);
  const isHeld = (event: EngineEvent) => event.type === "item.added" && hasText(event.item, "so far");
  return { session, release, events, untilHeld: await eventsUntil(events, isHeld) };
}

async function killPiOf(session: SessionId): Promise<void> {
  for (const pid of await pidsMatching(session)) process.kill(pid, "SIGKILL");
}

function hasText(item: TranscriptItem, text: string): boolean {
  return item.type === "assistant" && item.text === text;
}

function isAssistantItemUpdated(text: string): (event: EngineEvent) => boolean {
  return (event) => event.type === "item.updated" && hasText(event.item, text);
}

type ItemEvent = Extract<EngineEvent, { type: "item.added" | "item.updated" | "item.appended" }>;

function itemEventsOf(events: readonly EngineEvent[], itemId: string): ItemEvent[] {
  return events.filter((event): event is ItemEvent => {
    if (event.type === "item.appended") return event.itemId === itemId;
    return (event.type === "item.added" || event.type === "item.updated") && event.item.id === itemId;
  });
}

/** The event's type and the text it carries. */
function shownTextOf(event: ItemEvent): [string, string | undefined] {
  if (event.type === "item.appended") return [event.type, event.text];
  return [event.type, event.item.type === "assistant" ? event.item.text : undefined];
}

function announcementsOf(events: readonly EngineEvent[], itemId: string): TranscriptItem[] {
  return itemEventsOf(events, itemId).flatMap((event) => (event.type === "item.appended" ? [] : [event.item]));
}

function streamingSpanMs(events: readonly EngineEvent[], itemId: string): number {
  const times = itemEventsOf(events, itemId).map((event) => Date.parse(event.at));
  return times.at(-1)! - times[0]!;
}
