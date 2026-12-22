// One plain turn of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: a
// created session listed before it ran, a turn through the service with its marker in the session file, its items
// live (also resumed from a cursor on a second connection) equal to the stored transcript, and no process left after
// the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { AgentDefinition, Engine, EngineEvent, HarnessId, ModelId, SessionSummary, TurnId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { decodeTurnId } from "../../src/pi/ids";
import {
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  foldContext,
  reply,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "You are a test.", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const FINAL_ANSWER = "the final answer";

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;
let session: SessionSummary;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-session-turn-"));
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

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

function isTurnEnded(event: EngineEvent): boolean {
  return event.type === "turn.ended";
}

test("pi-bare is listed with the fake's models", async () => {
  const [harness, ...others] = await engine.harnesses();
  expect(others).toEqual([]);
  expect(harness!.id).toBe(PI_BARE);
  expect(harness!.capabilities).toBeInstanceOf(Set);
  expect(harness!.models.map((model) => model.id)).toContain(MODEL);
});

test("a created session is listed before it ran", async () => {
  session = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });

  const { items } = await engine.list();
  expect(items).toEqual([session]);
  expect(session).toMatchObject({ harness: PI_BARE, model: MODEL, workspace, status: "idle", harnessSessionId: session.id });
  expect((await engine.transcript(session.id)).items).toEqual([]);
});

test("one turn runs end to end, live and stored alike", async () => {
  const allEvents = engine.events({ all: true })[Symbol.asyncIterator]();
  const sessionEvents = engine.events({ session: session.id })[Symbol.asyncIterator]();
  const prompt = fakePiPrompt(
    "hello",
    reply("a first answer"),
    foldContext({ summary: "the greeting", fromTurn: 1, toTurn: 1 }),
    reply(FINAL_ANSWER),
  );

  const turn = await engine.send(session.id, { message: [{ type: "text", text: prompt }] });
  const result = await engine.awaitTurn(turn);
  const streamed = await collect(sessionEvents, isTurnEnded);

  expect(result.status).toBe("completed");
  expect(streamed.find(isTurnEnded)).toMatchObject({ turn, result });
  await expectMarkerBeforeUserEntry(turn);

  const { items: stored } = await engine.transcript(session.id);
  const streamedItems = streamed.flatMap((event) => (event.type === "item.added" ? [event.item] : []));
  expect(streamedItems).toEqual(stored);
  expect(stored.map((item) => item.type)).toContain("context_folded");
  expect(stored.at(-1)).toMatchObject({ type: "assistant", text: FINAL_ANSWER, turn });

  const allScope = await collect(allEvents, (event) => event.type === "session.updated" && event.summary.status === "idle");
  expect(new Set(allScope.map((event) => event.type))).toEqual(new Set(["session.updated"]));
  expect((await engine.getSession(session.id)).status).toBe("idle");

  await expectResumedOnSecondConnection(streamed);
});

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

async function expectMarkerBeforeUserEntry(turn: TurnId): Promise<void> {
  const { items } = await engine.list();
  const listed = items.find((summary) => summary.id === session.id)!;
  expect(listed.title).not.toBe("");
  const file = await sessionFileOf(session.id);
  const entries = (await readFile(file, "utf8"))
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => JSON.parse(line) as { type: string; customType?: string; data?: { turn?: string }; message?: { role: string } });
  const markerIndex = entries.findIndex(
    (entry) => entry.type === "custom" && entry.customType === "harness-bridge.turn" && entry.data?.turn === decodeTurnId(turn).key,
  );
  expect(markerIndex).toBeGreaterThan(0);
  expect(entries[markerIndex + 1]).toMatchObject({ type: "message", message: { role: "user" } });
}

async function sessionFileOf(id: string): Promise<string> {
  const { stdout } = await execFileAsync("find", [join(agentDir, "sessions"), "-name", `*_${id}.jsonl`]);
  return stdout.trim();
}

/** Events resumed from a cursor on another connection continue without loss or repeat. */
async function expectResumedOnSecondConnection(streamed: EngineEvent[]): Promise<void> {
  const resumeAfter = streamed.findIndex((event) => event.type === "item.added");
  const secondEngine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  try {
    const resumed = secondEngine.events({ session: session.id }, streamed[resumeAfter]!.cursor)[Symbol.asyncIterator]();
    const replayed = await collect(resumed, isTurnEnded);
    expect(replayed).toEqual(streamed.slice(resumeAfter + 1));
  } finally {
    await secondEngine.close();
  }
}

