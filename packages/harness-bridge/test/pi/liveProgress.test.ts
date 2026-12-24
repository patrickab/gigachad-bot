// The live events of the Pi engine end to end, on the fake Pi: the activities of a turn in order, the output of a running
// tool, the values standing given to a later subscription, and nothing of them in a replay.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, EngineEvent, HarnessId, ModelId, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import liveProgress from "../../src/pi/service/liveProgress";
import { isLiveEvent } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, reply, toolCall } from "../support/fakePi";

const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;

let root: string;
let engine: Engine;
let session: SessionId;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-live-progress-"));
  const [agentDir, workspace] = [join(root, "agent"), join(root, "workspace")];
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir: join(root, "state"), piCommand: fakePiNativeCommand() });
  session = (await engine.createSession({ agent: AGENT, harness: "pi-bare" as HarnessId, model: MODEL, workspace })).id;
});

afterAll(async () => {
  await engine.close();
  await stopService(join(root, "state"));
  await rm(root, { recursive: true, force: true });
});

/** The session's events up to the first `isLast` accepts. */
async function eventsUntil(isLast: (event: EngineEvent) => boolean, from?: EngineEvent["cursor"]): Promise<EngineEvent[]> {
  const seen: EngineEvent[] = [];
  for await (const event of engine.events({ session }, from)) {
    seen.push(event);
    if (isLast(event)) return seen;
  }
  throw new Error(`The events ended early: ${JSON.stringify(seen)}`);
}

test(
  "a turn shows what it does and a tool's output while it runs, then neither",
  async () => {
    const watched = eventsUntil((event) => event.type === "activity" && event.activity === null);
    const call = toolCall({ name: "bash", input: { command: "make" }, output: "one\ntwo", partialOutputs: ["one", "one\ntwo"] });
    const turn = await engine.send(session, { message: [{ type: "text", text: fakePiPrompt(call, reply("done")) }] });

    // A subscription made while the tool runs starts with the values standing.
    await eventsUntil((event) => event.type === "tool.output" && event.output !== null);
    const joined = await eventsUntil((event) => event.type === "tool.output");
    expect(joined.map((event) => event.type)).toEqual(["activity", "tool.output"]);

    await engine.awaitTurn(turn);
    const events = await watched;
    const kinds = events.flatMap((event) => (event.type === "activity" ? [event.activity?.kind ?? null] : []));
    expect(kinds).toEqual(["waiting", "calling", "tools", "waiting", "writing", null]);
    const outputs = events.flatMap((event) => (event.type === "tool.output" ? [event.output] : []));
    expect(outputs).toEqual(["one", "one\ntwo", null]);
    const calls = events.flatMap((event) => (event.type === "item.added" && event.item.type === "tool_call" ? [event.item.callId] : []));
    const tools = events.find((event) => event.type === "activity" && event.activity?.kind === "tools");
    expect(tools).toMatchObject({ activity: { callIds: calls, startedAt: { [calls[0]!]: expect.any(String) } } });

    const replayed = await eventsUntil((event) => event.type === "turn.ended", events[0]!.cursor);
    expect(replayed.filter(isLiveEvent)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

/** What the group publishes for Pi's `records`, on a session of its own: the fake Pi runs no calls in parallel. */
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
