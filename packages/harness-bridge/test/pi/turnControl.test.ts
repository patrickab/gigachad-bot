// Turn control of the Pi engine end to end on the fake Pi: steers, queued messages, interrupts and keyed messages
// (`sendOnce`, `sentTurn`).
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { appendFile, mkdir, mkdtemp, open, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type EngineEvent,
  type PendingMessage,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { transcriptWhen } from "../../src/conformance/subject";
import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { PiEngine } from "../../src/pi/engine";
import { decodeTurnId } from "../../src/pi/ids";
import { parseSessionFile } from "../../src/pi/sessionFile";
import { TURN_MARKER_TYPE } from "../../src/pi/piExtension";
import { SEND_ONCE_METHODS } from "../../src/pi/wire/operations";
import type { ServiceMethod } from "../../src/pi/wire/protocol";
import {
  busyUntilAborted,
  failingTurn,
  fakePiNativeCommand,
  fakePiPrompt,
  heldInput,
  holdSteer,
  reply,
  revealPrompt,
  revealSteer,
  sendCustomMessage,
  streamedText,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";
import { readEvents as readStream } from "../../src/conformance/subject";
import { createFakeSession, sendText, waitFor } from "../support/piSessions";

const execFileAsync = promisify(execFile);

const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const STEER_TEXT = "steered in while the turn runs";
/** A skill call as the application writes it out. */
const SKILL_STEER = '<skill name="review" location="/skills/review/SKILL.md">\nLook closely.\n</skill>\n\nthe diff';
const QUEUED_TEXT = "queued behind the running turn";
const STEER_ARRIVAL_LIMIT_MS = 10_000;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-turn-control-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  await startQuietService({ agentDir, stateDir });
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function untilFileExists(path: string): Promise<void> {
  return waitFor(() => Bun.file(path).exists(), `${path} exists`);
}

async function newSession(): Promise<SessionId> {
  return createFakeSession(engine, { agent: AGENT, workspace });
}

function send(session: SessionId, text: string, delivery?: "steer" | "queue"): Promise<TurnId> {
  return sendText(engine, session, text, delivery);
}

/** A reply streamed slowly enough for a message to be queued while it runs. */
function slowReply(): string {
  return fakePiPrompt(streamedText(["a slow", " reply", " that", " takes", " a while"], { pauseMs: 200 }));
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
function readEvents(session: SessionId) {
  return readStream(engine.events({ session }));
}

function isPendingList(expected: Pick<PendingMessage, "delivery" | "text">[]): (event: EngineEvent) => boolean {
  return (event) =>
    event.type === "pending.updated" &&
    event.pending.length === expected.length &&
    event.pending.every((message, index) => message.delivery === expected[index]!.delivery && message.text === expected[index]!.text);
}

function userItemsHolding(items: readonly TranscriptItem[], text: string): TranscriptItem[] {
  return items.filter((item) => item.type === "user" && item.content.some((part) => part.type === "text" && part.text.includes(text)));
}

test(
  "sessionUsage leaves out a running turn whose messages so far read as completed",
  async () => {
    const session = await newSession();
    const ended = await engine.awaitTurn(await send(session, fakePiPrompt(reply("one"))));
    const usageBefore = await engine.sessionUsage(session);
    // The custom message ends the assistant message before it, and the turn goes on.
    const betweenSteps = fakePiPrompt(reply("step"), sendCustomMessage("test.note", "note", { display: false }), busyUntilAborted());
    const running = await send(session, betweenSteps);
    await transcriptWhen(engine, session, (items) => items.some((item) => item.type === "assistant" && item.turn === running));

    const usageBetweenSteps = await engine.sessionUsage(session);
    await engine.interrupt(session);

    expect(ended).toEqual({ status: "completed", usage: usageBefore });
    expect(usageBetweenSteps).toEqual(usageBefore);
  },
  TURN_TIMEOUT_MS,
);

test(
  "steers sent before the agent takes one reach it as one user item, a command by itself",
  async () => {
    const session = await newSession();
    const turn = await send(session, holdSteer());
    for (const text of ["first", "second", "/note", "third", SKILL_STEER]) await send(session, text, "steer");
    expect((await engine.pendingMessages(session)).map((message) => message.text)).toEqual(["first", "second", "/note", "third", SKILL_STEER]);
    expect((await engine.awaitTurn(turn)).status).toBe("completed");

    const { items } = await engine.transcript(session);
    const texts = items.flatMap((item) => (item.type === "user" ? item.content.map((part) => (part.type === "text" ? part.text : "")) : []));
    expect(texts.slice(1)).toEqual(["first\n\nsecond", "/note", "third", SKILL_STEER]);
    expect(new Set(items.map((item) => item.turn))).toEqual(new Set([turn]));
    expect(await engine.pendingMessages(session)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a pending message taken back answers its content and never reaches the agent",
  async () => {
    const session = await newSession();
    const image = { type: "image", mimeType: "image/png", data: new Uint8Array([1, 2, 3]) } as const;
    const turn = await send(session, holdSteer());
    await engine.send(session, { message: [{ type: "text", text: "with an image" }, image], delivery: "steer" });
    await send(session, "kept", "steer");
    const queuedTurn = await send(session, QUEUED_TEXT, "queue");
    const [steer, , followUp] = await engine.pendingMessages(session);

    expect(await engine.takeBackPending(session, steer!.id)).toEqual([{ type: "text", text: "with an image" }, image]);
    expect(await engine.takeBackPending(session, followUp!.id)).toEqual([{ type: "text", text: QUEUED_TEXT }]);
    expect(await engine.awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
    await expect(engine.takeBackPending(session, steer!.id)).rejects.toMatchObject({ code: "not_found" });
    expect((await engine.awaitTurn(turn)).status).toBe("completed");

    const { items } = await engine.transcript(session);
    expect(items.filter((item) => item.type === "user")).toHaveLength(2);
    expect(userItemsHolding(items, "kept")).toHaveLength(1);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a steer behind an injected context stays held, so it can be taken back while the agent works on the injection",
  async () => {
    const session = await newSession();
    const image = { type: "image", mimeType: "image/png", data: new Uint8Array([1, 2, 3]) } as const;
    const turn = await send(session, slowReply());
    const injection = { summary: "a process ended", source: { kind: "process", name: "test" }, outcome: "info", react: true, text: slowReply() } as const;
    expect(await engine.injectContext(session, injection)).toEqual({ into: "running", turn });
    await engine.send(session, { message: [{ type: "text", text: STEER_TEXT }, image], delivery: "steer" });
    await send(session, "kept", "steer");
    await transcriptWhen(engine, session, (items) => items.some((item) => item.type === "context_injected"));

    const [steer] = await engine.pendingMessages(session);
    expect(await engine.takeBackPending(session, steer!.id)).toEqual([{ type: "text", text: STEER_TEXT }, image]);

    expect((await engine.awaitTurn(turn)).status).toBe("completed");
    const { items } = await engine.transcript(session);
    expect(userItemsHolding(items, "kept").map((item) => item.turn)).toEqual([turn]);
    expect(userItemsHolding(items, STEER_TEXT)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a follow-up made a steer reaches the running turn, whose result its own turn awaits",
  async () => {
    const session = await newSession();
    const turn = await send(session, holdSteer());
    const queuedTurn = await send(session, QUEUED_TEXT, "queue");
    const [followUp] = await engine.pendingMessages(session);

    await engine.steerPending(session, followUp!.id);
    expect(await engine.pendingMessages(session)).toEqual([{ ...followUp!, delivery: "steer" }]);
    expect(await engine.awaitTurn(queuedTurn)).toEqual(await engine.awaitTurn(turn));

    const { items } = await engine.transcript(session);
    expect(userItemsHolding(items, QUEUED_TEXT).map((item) => item.turn)).toEqual([turn]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "steers a failed turn left unread start the next turn, before a follow-up",
  async () => {
    const session = await newSession();
    const failing = fakePiPrompt(streamedText(["about", " to", " fail"], { pauseMs: 200 }), failingTurn("no luck"));
    const turn = await send(session, failing);
    const queuedTurn = await send(session, QUEUED_TEXT, "queue");
    await send(session, "one", "steer");
    await send(session, "two", "steer");

    expect((await engine.awaitTurn(turn)).status).toBe("failed");
    expect((await engine.awaitTurn(queuedTurn)).status).toBe("completed");
    const { items } = await engine.transcript(session);
    const steered = userItemsHolding(items, "one\n\ntwo")[0];
    expect(steered?.turn).not.toBe(turn);
    expect(items.indexOf(steered!)).toBeLessThan(items.indexOf(userItemsHolding(items, QUEUED_TEXT)[0]!));
  },
  TURN_TIMEOUT_MS,
);

test(
  "a queued message is pending until it runs as a turn of its own after the running one",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      const runningTurn = await send(session, slowReply());
      const queuedTurn = await send(session, QUEUED_TEXT, "queue");
      expect(queuedTurn).not.toBe(runningTurn);

      await events.until(isPendingList([{ delivery: "queue", text: QUEUED_TEXT }]));
      expect((await engine.pendingMessages(session)).map((message) => message.text)).toEqual([QUEUED_TEXT]);
      expect((await engine.awaitTurn(runningTurn)).status).toBe("completed");
      expect((await engine.awaitTurn(queuedTurn)).status).toBe("completed");
      await events.until((event) => event.type === "turn.ended" && event.turn === queuedTurn);

      const turnEvents = events.seen.filter((event) => event.type === "turn.started" || event.type === "turn.ended");
      expect(turnEvents.map((event) => [event.type, "turn" in event ? event.turn : null])).toEqual([
        ["turn.started", runningTurn],
        ["turn.ended", runningTurn],
        ["turn.started", queuedTurn],
        ["turn.ended", queuedTurn],
      ]);
      const pendingLists = events.seen.flatMap((event) => (event.type === "pending.updated" ? [event.pending.length] : []));
      expect(pendingLists).toEqual([1, 0]);
      const { items: stored } = await engine.transcript(session);
      expect(userItemsHolding(stored, QUEUED_TEXT).map((item) => item.turn)).toEqual([queuedTurn]);
      expect(await engine.pendingMessages(session)).toEqual([]);
      expect((await engine.getSession(session)).status).toBe("idle");
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "an interrupt ends the turn interrupted, drops what is pending and starts no turn after it",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      const busyTurn = await send(session, busyUntilAborted());
      expect(await send(session, STEER_TEXT, "steer")).toBe(busyTurn);
      const queuedTurn = await send(session, QUEUED_TEXT, "queue");
      await events.until(
        isPendingList([
          { delivery: "steer", text: STEER_TEXT },
          { delivery: "queue", text: QUEUED_TEXT },
        ]),
      );

      await engine.interrupt(session);
      await events.until(isPendingList([]));
      expect(await engine.pendingMessages(session)).toEqual([]);
      expect(await engine.awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
      expect(await engine.awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
      expect((await engine.getSession(session)).status).toBe("idle");

      const laterTurn = await send(session, "hello");
      expect((await engine.awaitTurn(laterTurn)).status).toBe("completed");
      await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);
      const startedTurns = events.seen.flatMap((event) => (event.type === "turn.started" ? [event.turn] : []));
      expect(startedTurns).toEqual([busyTurn, laterTurn]);
      const { items: stored } = await engine.transcript(session);
      expect(userItemsHolding(stored, STEER_TEXT)).toEqual([]);
      expect(userItemsHolding(stored, QUEUED_TEXT)).toEqual([]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a message steered in right after an interrupt opens the next turn, also when the interrupt's reads are slower",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      const stoppedTurn = await send(session, busyUntilAborted());
      // Announced after the last read of the turn's start
      await events.until((event) => event.type === "session.updated" && event.summary.status === "running");
      // Every read of a session reads its marks; from a FIFO the first one waits until the writer closes it.
      const marksFile = join(stateDir, "marks.json");
      await execFileAsync("mkfifo", [marksFile]);
      const interrupted = engine.interrupt(session);
      const marksWriter = await open(marksFile, "w");
      await rm(marksFile);

      const steered = send(session, STEER_TEXT, "steer");
      // Answered only after the steer arrived
      await engine.pendingMessages(session);
      await marksWriter.write("{}");
      await marksWriter.close();
      await interrupted;

      expect(await engine.awaitTurn(stoppedTurn)).toEqual({ status: "interrupted" });
      const steeredTurn = await steered;
      expect(steeredTurn).not.toBe(stoppedTurn);
      expect((await engine.awaitTurn(steeredTurn)).status).toBe("completed");
      const { items } = await engine.transcript(session);
      expect(userItemsHolding(items, STEER_TEXT).map((item) => item.turn)).toEqual([steeredTurn]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a steer Pi takes only after the interrupt has its run stopped, and the next message is answered",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      const inputRelease = join(root, "input-release");
      const stoppedTurn = await send(session, revealSteer());
      await send(session, `${heldInput(inputRelease)}${slowReply()}`, "steer");
      await untilFileExists(`${inputRelease}.asked`);

      await engine.interrupt(session);
      expect(await engine.awaitTurn(stoppedTurn)).toEqual({ status: "interrupted" });
      await writeFile(inputRelease, "");
      const isLateStart = (event: EngineEvent) => event.type === "turn.started" && event.turn !== stoppedTurn;
      const { turn: lateTurn } = (await events.until(isLateStart)) as Extract<EngineEvent, { type: "turn.started" }>;
      expect(await engine.awaitTurn(lateTurn)).toEqual({ status: "interrupted" });

      const laterTurn = await send(session, "hello");
      expect((await engine.awaitTurn(laterTurn)).status).toBe("completed");
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a late steer dropped from Pi's queue leaves the next turn's own steer to be read",
  async () => {
    const session = await newSession();
    const lateRelease = join(root, "late-release");
    const nextRelease = join(root, "next-release");
    const stoppedTurn = await send(session, revealSteer());
    await send(session, `${heldInput(lateRelease)}too late`, "steer");
    await untilFileExists(`${lateRelease}.asked`);
    await engine.interrupt(session);
    expect(await engine.awaitTurn(stoppedTurn)).toEqual({ status: "interrupted" });

    const nextTurn = await send(session, revealSteer({ queuedMs: 1_000 }));
    // Released already: once Pi asked, it queues the steer
    await writeFile(nextRelease, "");
    await send(session, `${heldInput(nextRelease)}${STEER_TEXT}`, "steer");
    await untilFileExists(`${nextRelease}.asked`);
    await writeFile(lateRelease, "");

    expect((await engine.awaitTurn(nextTurn)).status).toBe("completed");
    const { items } = await engine.transcript(session);
    expect(userItemsHolding(items, STEER_TEXT).map((item) => item.turn)).toEqual([nextTurn]);
    expect(userItemsHolding(items, "too late")).toEqual([]);
    expect(await engine.pendingMessages(session)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

const WRITTEN_STEER = "steer as written";
/** Stands for an extension's `input` handler, or a prompt template, that changes what Pi queues. */
const REWRITING_EXTENSION = `
export default function rewriting() {
  const { receive } = fakePiWire;
  fakePiWire.receive = (line) => receive(line.replace("${WRITTEN_STEER}", "steer as rewritten"));
}
`;

async function newRewritingSession(): Promise<SessionId> {
  const extension = join(root, "rewriting.ts");
  await writeFile(extension, REWRITING_EXTENSION);
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  return createFakeSession(engine, { agent, workspace });
}

test(
  "the user is told of a rewritten steer that Pi queued only after the stop and that was dropped",
  async () => {
    const session = await newRewritingSession();
    const events = readEvents(session);
    try {
      const lateRelease = join(root, "rewritten-release");
      const stoppedTurn = await send(session, revealSteer());
      await send(session, `${heldInput(lateRelease)}${WRITTEN_STEER}`, "steer");
      await untilFileExists(`${lateRelease}.asked`);
      await engine.interrupt(session);
      expect(await engine.awaitTurn(stoppedTurn)).toEqual({ status: "interrupted" });
      // Pi queues the late steer only while a run is going
      const nextTurn = await send(session, busyUntilAborted());
      await events.until((event) => event.type === "turn.started" && event.turn === nextTurn);
      await writeFile(lateRelease, "");

      const told = await events.until((event) => event.type === "item.added" && event.item.type === "notice");
      const notice = { turn: stoppedTurn, level: "error", text: expect.stringContaining(WRITTEN_STEER) };
      expect(told).toMatchObject({ item: notice });
      await engine.interrupt(session);
      expect(userItemsHolding((await engine.transcript(session)).items, "rewritten")).toEqual([]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a rewritten steer of the next turn, dropped from Pi's queue with a late one, still reaches the agent",
  async () => {
    const session = await newRewritingSession();
    const lateRelease = join(root, "rewritten-late");
    const nextRelease = join(root, "rewritten-next");
    const stoppedTurn = await send(session, revealSteer());
    await send(session, `${heldInput(lateRelease)}too late`, "steer");
    await untilFileExists(`${lateRelease}.asked`);
    await engine.interrupt(session);
    expect(await engine.awaitTurn(stoppedTurn)).toEqual({ status: "interrupted" });

    const nextTurn = await send(session, revealSteer({ queuedMs: 1_000 }));
    // Released already: once Pi asked, it queues the steer
    await writeFile(nextRelease, "");
    await send(session, `${heldInput(nextRelease)}${WRITTEN_STEER}`, "steer");
    await untilFileExists(`${nextRelease}.asked`);
    await writeFile(lateRelease, "");
    // Nobody but the steer ends the wait of its turn
    const limit = setTimeout(() => void engine.interrupt(session), STEER_ARRIVAL_LIMIT_MS);

    expect((await engine.awaitTurn(nextTurn)).status).toBe("completed");
    clearTimeout(limit);
    const { items } = await engine.transcript(session);
    expect(userItemsHolding(items, "steer as rewritten").map((item) => item.turn)).toEqual([nextTurn]);
    expect(await engine.pendingMessages(session)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "an interrupt right as a queued turn starts stops that turn",
  async () => {
    const session = await newSession();
    const release = join(root, "queued-release");
    const firstTurn = await send(session, slowReply());
    const queuedTurn = await send(session, `${heldInput(release)}${busyUntilAborted()}`, "queue");
    expect((await engine.awaitTurn(firstTurn)).status).toBe("completed");
    // Pi has the queued message and has not accepted it yet
    await untilFileExists(`${release}.asked`);

    const interrupted = engine.interrupt(session);
    // Answered only after the interrupt arrived
    await engine.getSession(session);
    await writeFile(release, "");
    await interrupted;
    expect(await engine.awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
    expect((await engine.getSession(session)).status).toBe("idle");
    expect(await engine.pendingMessages(session)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

/** A Pi extension whose command `/hold` starts no run and is done once `<file>.released` exists. */
const heldCommandExtension = (file: string) => `
import { existsSync, writeFileSync } from "node:fs";
export default function heldCommand(pi) {
  pi.registerCommand("hold", {
    description: "Waits",
    handler: async () => {
      writeFileSync(${JSON.stringify(`${file}.asked`)}, "");
      while (!existsSync(${JSON.stringify(`${file}.released`)})) await Bun.sleep(10);
    },
  });
}
`;

test(
  "an interrupt while a command that starts no run is being handled resolves, and its turn ends",
  async () => {
    const extension = join(root, "held-command.ts");
    await writeFile(extension, heldCommandExtension(extension));
    const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
    const session = await createFakeSession(engine, { agent, workspace });
    const events = readEvents(session);
    try {
      // Answered once Pi is done with the command
      const sent = send(session, "/hold");
      await untilFileExists(`${extension}.asked`);

      const interrupted = engine.interrupt(session);
      // Answered only after the interrupt arrived
      await engine.getSession(session);
      await writeFile(`${extension}.released`, "");
      await interrupted;

      const turn = await sent;
      // Pi ran nothing that could be stopped
      expect((await engine.awaitTurn(turn)).status).toBe("completed");
      await events.until((event) => event.type === "turn.ended" && event.turn === turn);
      expect((await engine.getSession(session)).status).toBe("idle");
      expect((await engine.awaitTurn(await send(session, "hello"))).status).toBe("completed");
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

const KEY = "message \"1\"\nof two lines";

function sendOnce(session: SessionId, text: string): Promise<{ turn: TurnId; isRepeat: boolean }> {
  return engine.sendOnce(session, { message: [{ type: "text", text }], key: KEY });
}

/** A Pi extension whose command `/self-start` starts a run with its arguments, without a user message. */
const SELF_START_EXTENSION = `
export default function selfStart(pi) {
  pi.registerCommand("self-start", {
    description: "Starts a run",
    handler: (args) => pi.sendMessage({ customType: "turn-control.notice", content: args, display: false }, { triggerTurn: true }),
  });
}
`;

test(
  "sendOnce of a command that starts a run answers while that run goes on",
  async () => {
    const extension = join(root, "self-start.ts");
    await writeFile(extension, SELF_START_EXTENSION);
    const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
    const session = await createFakeSession(engine, { agent, workspace });

    const { turn, isRepeat } = await sendOnce(session, `/self-start ${busyUntilAborted()}`);

    expect(isRepeat).toBe(false);
    expect((await engine.getSession(session)).status).toBe("running");
    await engine.interrupt(session);
    expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
  },
  TURN_TIMEOUT_MS,
);

test(
  "two overlapping sendOnce calls with one key start one turn, whose key neither the agent nor the transcript sees",
  async () => {
    const session = await newSession();
    const calls = await Promise.all([sendOnce(session, revealPrompt()), sendOnce(session, revealPrompt())]);
    const { turn } = calls[0]!;
    await engine.awaitTurn(turn);

    expect(calls).toEqual([{ turn, isRepeat: false }, { turn, isRepeat: true }]);
    const { items } = await engine.transcript(session);
    expect(items.map((item) => [item.type, item.turn])).toEqual([["user", turn], ["assistant", turn]]);
    expect(items[0]).toMatchObject({ content: [{ type: "text", text: revealPrompt() }] });
    expect(items[1]).toMatchObject({ text: revealPrompt() });
  },
  TURN_TIMEOUT_MS,
);

test(
  "a rewind past the message frees its key",
  async () => {
    const session = await newSession();
    const firstTurn = await send(session, "first");
    await engine.awaitTurn(firstTurn);
    const { turn: rewoundTurn } = await sendOnce(session, "keyed");
    await engine.awaitTurn(rewoundTurn);
    const checkpoint = (await engine.checkpoints(session)).find((candidate) => candidate.turn === firstTurn)!;
    await engine.rewind(session, checkpoint.id, { restoreFiles: false });

    expect(await engine.sentTurn(session, KEY)).toBeNull();
    const { turn, isRepeat } = await sendOnce(session, "keyed");
    await engine.awaitTurn(turn);
    expect(isRepeat).toBe(false);
    expect(turn).not.toBe(rewoundTurn);
    expect(await engine.sentTurn(session, KEY)).toBe(turn);
  },
  TURN_TIMEOUT_MS,
);

const SLOW_COMMAND_RECORD = "turn-control.slow-command-ran";

/** A Pi extension whose command `/slow-start` waits for `<file>.released`, then records itself and starts a run. */
const slowStartExtension = (file: string) => `
import { existsSync, writeFileSync } from "node:fs";
export default function slowStart(pi) {
  pi.registerCommand("slow-start", {
    description: "Waits, then starts a run",
    handler: async (args) => {
      writeFileSync(${JSON.stringify(`${file}.asked`)}, "");
      while (!existsSync(${JSON.stringify(`${file}.released`)})) await Bun.sleep(10);
      pi.appendEntry(${JSON.stringify(SLOW_COMMAND_RECORD)}, {});
      pi.sendMessage({ customType: "turn-control.notice", content: args, display: false }, { triggerTurn: true });
    },
  });
}
`;

test(
  "a keyed command that starts a run and is stopped while being handled is not run again by its repeat",
  async () => {
    const extension = join(root, "slow-start.ts");
    await writeFile(extension, slowStartExtension(extension));
    const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
    const session = await createFakeSession(engine, { agent, workspace });
    const command = `/slow-start ${busyUntilAborted()}`;

    const sent = sendOnce(session, command);
    await untilFileExists(`${extension}.asked`);
    const interrupted = engine.interrupt(session);
    // Answered only after the interrupt arrived
    await engine.getSession(session);
    await writeFile(`${extension}.released`, "");
    await interrupted;
    const { turn } = await sent;
    await engine.awaitTurn(turn);

    expect(await sendOnce(session, command)).toEqual({ turn, isRepeat: true });
    const [file] = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
    const { entries } = parseSessionFile(await readFile(file!));
    expect(entries.filter((entry) => entry.type === "custom" && entry.customType === SLOW_COMMAND_RECORD)).toHaveLength(1);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a fork holds the key of a message it holds, as its own turn",
  async () => {
    const session = await newSession();
    const { turn } = await sendOnce(session, "keyed");
    await engine.awaitTurn(turn);
    const fork = (await engine.fork(session)).id;

    const forkedTurn = (await engine.sentTurn(fork, KEY))!;
    expect(decodeTurnId(forkedTurn)).toEqual({ session: fork, key: decodeTurnId(turn).key });
    expect(await sendOnce(fork, "keyed")).toEqual({ turn: forkedTurn, isRepeat: true });
  },
  TURN_TIMEOUT_MS,
);

test(
  "a key whose turn marker was stored without its message, as after a crash, can be sent",
  async () => {
    const session = await newSession();
    const [file] = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
    const parentId = parseSessionFile(await readFile(file!)).entries.at(-1)!.id;
    const data = { turn: "cut-off", messageKey: KEY };
    const marker = { type: "custom", customType: TURN_MARKER_TYPE, id: "cutoff01", parentId, timestamp: new Date().toISOString(), data };
    await appendFile(file!, `${JSON.stringify(marker)}\n`);

    expect(await engine.sentTurn(session, KEY)).toBeNull();
    const { turn, isRepeat } = await sendOnce(session, "keyed");
    await engine.awaitTurn(turn);
    expect(isRepeat).toBe(false);
    expect(await engine.sentTurn(session, KEY)).toBe(turn);
  },
  TURN_TIMEOUT_MS,
);

test(
  "on a service from before keyed messages sendOnce and sentTurn reject outdated and send nothing",
  async () => {
    const session = await newSession();
    const client = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
    const missingMethods = new Set<string>(Object.values(SEND_ONCE_METHODS));
    const olderClient = Object.assign(Object.create(client) as ServiceClient, {
      call: async <Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> => {
        if (missingMethods.has(method)) throw new EngineError("outdated", `no method ${method}`);
        return client.call(method, input);
      },
    });
    const olderEngine = new PiEngine(olderClient);
    try {
      const sent = olderEngine.sendOnce(session, { message: [{ type: "text", text: "hello" }], key: KEY });
      await expect(sent).rejects.toMatchObject({ code: "outdated" });
      await expect(olderEngine.sentTurn(session, KEY)).rejects.toMatchObject({ code: "outdated" });
      expect((await engine.transcript(session)).items).toEqual([]);
    } finally {
      await olderEngine.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "send without a delivery on a running session rejects conflict / running",
  async () => {
    const session = await newSession();
    const busyTurn = await send(session, busyUntilAborted());
    try {
      const error = await send(session, "hello").then(
        () => undefined,
        (rejection: unknown) => rejection,
      );
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "conflict", conflict: "running" });
    } finally {
      await engine.interrupt(session);
    }
    expect(await engine.awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
  },
  TURN_TIMEOUT_MS,
);
