// Live previews of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: an
// assistant message's first item is announced while the message still streams (so a turn held open by `holdSteer`
// can be steered after it), and merging `item.added` / `item.updated` by id, live and replayed from a cursor on a
// second connection, gives exactly the stored transcript; a message rebuilt from Pi's wire deltas (no message on
// `message_update`) shows its text, reasoning and tool call growing with their final ids and `at`; a message of many
// deltas gives at most one `item.updated` per preview interval.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  Engine,
  EngineEvent,
  HarnessId,
  ModelId,
  SessionId,
  TranscriptItem,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { PREVIEW_INTERVAL_MS } from "../../src/pi/service/liveSession";
import {
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  holdSteer,
  reasoning,
  streamedText,
  toolCall,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const STEER_TEXT = "steered in after the first item showed";
const STREAM_PAUSE_MS = 20;
const MANY_DELTAS = 400;
const MANY_DELTAS_PAUSE_MS = 2;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-previews-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function newSession(): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

function send(session: SessionId, text: string, delivery?: "steer"): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }], ...(delivery === undefined ? {} : { delivery }) });
}

/** Reads `events` until `isLast` holds for one, which is included. */
async function collect(events: AsyncIterator<EngineEvent>, isLast: (event: EngineEvent) => boolean): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  while (true) {
    const { done, value } = await events.next();
    if (done) throw new Error(`The events ended before the last one expected: ${JSON.stringify(collected)}`);
    collected.push(value);
    if (isLast(value)) return collected;
  }
}

/** The items of `events` merged by id as a consumer does: first seen first, each as last announced. */
function mergedItems(events: readonly EngineEvent[]): TranscriptItem[] {
  const itemsById = new Map<string, TranscriptItem>();
  for (const event of events) {
    if (event.type === "item.added" || event.type === "item.updated") itemsById.set(event.item.id, event.item);
  }
  return [...itemsById.values()];
}

function isTurnEnded(event: EngineEvent): boolean {
  return event.type === "turn.ended";
}

function isAssistantItemAdded(event: EngineEvent): boolean {
  return event.type === "item.added" && event.item.type === "assistant";
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

test(
  "an assistant message's first item arrives before the message ends, so a held turn is steered after it",
  async () => {
    const session = await newSession();
    const events = engine.events({ session })[Symbol.asyncIterator]();
    try {
      const turn = await send(session, holdSteer());
      // `holdSteer` ends its first message only on reading a steer: this item comes from a message still streaming.
      const untilFirstItem = await collect(events, isAssistantItemAdded);
      expect(untilFirstItem.some(isTurnEnded)).toBe(false);

      expect(await send(session, STEER_TEXT, "steer")).toBe(turn);
      expect((await engine.awaitTurn(turn)).status).toBe("completed");
      const streamed = [...untilFirstItem, ...(await collect(events, isTurnEnded))];

      const { items: stored } = await engine.transcript(session);
      const steerItem = stored.find((item) => item.type === "user" && item.content.some((part) => part.type === "text" && part.text === STEER_TEXT));
      expect(steerItem?.turn).toBe(turn);
      expect(mergedItems(streamed)).toEqual(stored);
    } finally {
      await events.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "items merged by id from item.added / item.updated equal the stored transcript, live and replayed from a cursor",
  async () => {
    const session = await newSession();
    const events = engine.events({ session })[Symbol.asyncIterator]();
    const prompt = fakePiPrompt(reasoning("thinking it over"), streamedText(["a reply", " streamed", " in parts"], { pauseMs: STREAM_PAUSE_MS }));
    let streamed: EngineEvent[];
    try {
      await send(session, prompt);
      streamed = await collect(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await engine.transcript(session);
    const assistantItem = stored.find((item) => item.type === "assistant");
    expect(assistantItem).toMatchObject({ text: "a reply streamed in parts" });
    expect(streamed.some((event) => event.type === "item.updated" && event.item.id === assistantItem?.id)).toBe(true);
    expect(mergedItems(streamed)).toEqual(stored);

    const [first] = streamed;
    const secondEngine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
    try {
      const replayed = await collect(secondEngine.events({ session }, first!.cursor)[Symbol.asyncIterator](), isTurnEnded);
      expect(mergedItems([first!, ...replayed])).toEqual(stored);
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
    const events = engine.events({ session })[Symbol.asyncIterator]();
    const chunks = ["one", " two", " three"];
    const prompt = fakePiPrompt(
      reasoning("weighing it"),
      toolCall({ name: "lookup", input: { query: "x" }, output: "found x" }),
      streamedText(chunks, { pauseMs: PREVIEW_INTERVAL_MS + STREAM_PAUSE_MS }),
    );
    let streamed: EngineEvent[];
    try {
      await send(session, prompt);
      streamed = await collect(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await engine.transcript(session);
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
    const answerTexts = announcementsOf(streamed, answerItem.id).map((item) => (item.type === "assistant" ? item.text : ""));
    expect(answerTexts).toEqual(["one", "one two", "one two three"]);
    expect(mergedItems(streamed)).toEqual(stored);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a tool call shows its arguments while they stream, and an edit's result carries its patch",
  async () => {
    const session = await newSession();
    const events = engine.events({ session })[Symbol.asyncIterator]();
    const input = { path: "a.txt", content: "x".repeat(200) };
    const patch = "--- a.txt\n+++ a.txt\n@@ -1 +1 @@\n-old\n+new\n";
    const inputPauseMs = 2 * PREVIEW_INTERVAL_MS;
    let streamed: EngineEvent[];
    try {
      await send(session, fakePiPrompt(toolCall({ name: "edit", input, output: "Replaced", details: { patch, other: "unread" }, inputPauseMs })));
      streamed = await collect(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await engine.transcript(session);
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
    expect(mergedItems(streamed)).toEqual(stored);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a message of many deltas gives at most one item.updated per preview interval, and its end",
  async () => {
    const session = await newSession();
    const events = engine.events({ session })[Symbol.asyncIterator]();
    const chunks = Array.from({ length: MANY_DELTAS }, (_, index) => `chunk ${index} `);
    let streamed: EngineEvent[];
    try {
      await send(session, streamedText(chunks, { pauseMs: MANY_DELTAS_PAUSE_MS }));
      streamed = await collect(events, isTurnEnded);
    } finally {
      await events.return?.();
    }

    const { items: stored } = await engine.transcript(session);
    const assistantItem = stored.find((item) => item.type === "assistant")!;
    expect(assistantItem).toMatchObject({ text: chunks.join("") });
    expect(mergedItems(streamed)).toEqual(stored);

    const updateCount = streamed.filter((event) => event.type === "item.updated" && event.item.id === assistantItem.id).length;
    const previewIntervalCount = Math.floor(streamingSpanMs(streamed, assistantItem.id) / PREVIEW_INTERVAL_MS);
    // One per interval, one held back past the last interval's start, and the message's end.
    expect(updateCount).toBeLessThanOrEqual(previewIntervalCount + 2);
    expect(updateCount).toBeLessThan(MANY_DELTAS / 10);
  },
  TURN_TIMEOUT_MS,
);

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

/** The item of `itemId` as each `item.added` / `item.updated` of `events` announced it, in order. */
function announcementsOf(events: readonly EngineEvent[], itemId: string): TranscriptItem[] {
  return events.flatMap((event) => {
    const isOfItem = (event.type === "item.added" || event.type === "item.updated") && event.item.id === itemId;
    return isOfItem ? [event.item] : [];
  });
}

/** The longest an item streamed, from its `item.added` to its last `item.updated`, in ms. */
function streamingSpanMs(events: readonly EngineEvent[], itemId: string): number {
  const times = events.flatMap((event) => {
    const isOfItem = (event.type === "item.added" || event.type === "item.updated") && event.item.id === itemId;
    return isOfItem ? [Date.parse(event.at)] : [];
  });
  return times.at(-1)! - times[0]!;
}
