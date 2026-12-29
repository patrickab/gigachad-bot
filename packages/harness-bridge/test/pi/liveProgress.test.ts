// Tests the live events of a running turn: its activity and the output of running tools.
import { beforeAll, expect, test } from "bun:test";
import type { EngineEvent, SessionId } from "harness-bridge";

import liveProgress from "../../src/pi/service/liveProgress";
import { EMPTY_AGENT, eventsUntil, isLiveEvent } from "../../src/conformance/subject";
import { fakePiPrompt, reply, toolCall } from "../support/fakePi";
import { usePi } from "../support/quietService";
import { createFakeSession, sendText } from "../support/piSessions";

const TURN_TIMEOUT_MS = 30_000;

const home = usePi();
let session: SessionId;

beforeAll(async () => {
  session = await createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
});

async function sessionEventsUntil(isLast: (event: EngineEvent) => boolean, from?: EngineEvent["cursor"]): Promise<EngineEvent[]> {
  const events = home.engine.events({ session }, from)[Symbol.asyncIterator]();
  try {
    return await eventsUntil(events, isLast);
  } finally {
    await events.return?.();
  }
}

test(
  "a turn shows what it does and a tool's output while it runs, then neither",
  async () => {
    const watched = sessionEventsUntil((event) => event.type === "activity" && event.activity === null);
    const call = toolCall({ name: "bash", input: { command: "make" }, output: "one\ntwo", partialOutputs: ["one", "one\ntwo"] });
    const turn = await sendText(home.engine, session, fakePiPrompt(call, reply("done")));

    // A subscription made while the tool runs starts with the values standing.
    await sessionEventsUntil((event) => event.type === "tool.output" && event.output !== null);
    const joined = await sessionEventsUntil((event) => event.type === "tool.output");
    expect(joined.map((event) => event.type)).toEqual(["activity", "tool.output"]);

    await home.engine.awaitTurn(turn);
    const events = await watched;
    const kinds = events.flatMap((event) => (event.type === "activity" ? [event.activity?.kind ?? null] : []));
    expect(kinds).toEqual(["waiting", "calling", "tools", "waiting", "writing", null]);
    const outputs = events.flatMap((event) => (event.type === "tool.output" ? [event.output] : []));
    expect(outputs).toEqual(["one", "one\ntwo", null]);
    const calls = events.flatMap((event) => (event.type === "item.added" && event.item.type === "tool_call" ? [event.item.callId] : []));
    const tools = events.find((event) => event.type === "activity" && event.activity?.kind === "tools");
    expect(tools).toMatchObject({ activity: { callIds: calls, startedAt: { [calls[0]!]: expect.any(String) } } });

    const replayed = await sessionEventsUntil((event) => event.type === "turn.ended", events[0]!.cursor);
    expect(replayed.filter(isLiveEvent)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

// On a session of its own: the fake Pi runs no calls in parallel.
function publishedFor(records: object[]): object[] {
  const published: object[] = [];
  let observe: (record: object) => void = () => {};
  const live = { id: "s", activeTurnKey: "t", observe: (observer: typeof observe) => (observe = observer), onExit: () => {} };
  const service = { publishLive: (_id: string, event: object) => published.push(event), clearLive: () => {} };
  const sessions = {
    onLiveSessionStarted: (start: (session: typeof live) => void) => start(live),
    onTurnEnded: () => {},
    onSessionDeleted: () => {},
  };
  liveProgress.register({ service, sessions } as unknown as Parameters<typeof liveProgress.register>[0]);
  for (const record of records) observe(record);
  return published;
}

const outputOf = (toolCallId: string, text: string) => ({
  type: "tool_execution_update",
  toolCallId,
  partialResult: { content: [{ type: "text", text }] },
});

test("a finished call keeps its output until its result comes, a nested one until it ends", () => {
  const untilTheEnd = [
    { type: "tool_execution_start", toolCallId: "a" },
    { type: "tool_execution_start", toolCallId: "b" },
    { type: "tool_execution_start", toolCallId: "b/1", parentToolCallId: "b" },
    outputOf("a", "done"),
    { type: "tool_execution_end", toolCallId: "a" },
  ];
  const cleared = (callId: string) => ({ type: "tool.output", callId, output: null });

  const whileItsSiblingRuns = publishedFor(untilTheEnd);
  expect(whileItsSiblingRuns).not.toContainEqual(cleared("a"));
  expect(whileItsSiblingRuns.at(-1)).toMatchObject({ activity: { kind: "tools", callIds: ["b", "b/1"] } });

  const nestedEnd = { type: "tool_execution_end", toolCallId: "b/1", parentToolCallId: "b" };
  const result = { type: "message_end", message: { role: "toolResult", toolCallId: "a" } };
  const afterItsResult = publishedFor([...untilTheEnd, nestedEnd, result]);
  expect(afterItsResult).toContainEqual(cleared("b/1"));
  expect(afterItsResult.at(-1)).toEqual(cleared("a"));
});
