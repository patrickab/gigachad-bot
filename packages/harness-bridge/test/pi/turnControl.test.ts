// Turn control of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: a steer
// read inside the running turn, a queued message run as a turn of its own, an interrupt that drops what is pending
// and starts nothing after it, steers that arrive or are taken by Pi only after it, `send` refused on a running session, `sessionUsage` between two steps of a running turn,
// and no process left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, open, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type EngineEvent,
  type HarnessId,
  type ModelId,
  type PendingMessage,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { transcriptWhen } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import {
  busyUntilAborted,
  failingTurn,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  heldInput,
  holdSteer,
  reply,
  revealSteer,
  sendCustomMessage,
  streamedText,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const STEER_TEXT = "steered in while the turn runs";
/** A skill call as the application writes it out. */
const SKILL_STEER = '<skill name="review" location="/skills/review/SKILL.md">\nLook closely.\n</skill>\n\nthe diff';
const QUEUED_TEXT = "queued behind the running turn";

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

async function newSession(): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

function send(session: SessionId, text: string, delivery?: "steer" | "queue"): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }], ...(delivery === undefined ? {} : { delivery }) });
}

/** A reply streamed slowly enough for a message to be queued while it runs. */
function slowReply(): string {
  return fakePiPrompt(streamedText(["a slow", " reply", " that", " takes", " a while"], { pauseMs: 200 }));
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
function readEvents(session: SessionId) {
  const iterator = engine.events({ session })[Symbol.asyncIterator]();
  const seen: EngineEvent[] = [];
  return {
    seen,
    async until(isWanted: (event: EngineEvent) => boolean): Promise<EngineEvent> {
      const earlier = seen.find(isWanted);
      if (earlier !== undefined) return earlier;
      while (true) {
        const step = await iterator.next();
        if (step.done) throw new Error(`The events ended early: ${JSON.stringify(seen)}`);
        seen.push(step.value);
        if (isWanted(step.value)) return step.value;
      }
    },
    close: async () => void (await iterator.return?.()),
  };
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

function addedItems(events: EngineEvent[]): TranscriptItem[] {
  return events.flatMap((event) => (event.type === "item.added" ? [event.item] : []));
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
  "a steer reaches the agent in the running turn and is a user item of that turn, live and stored",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      // Sent once `send` resolved, without waiting for an item: `holdSteer` waits for a steer after its first message,
      // so one that arrives earlier stays queued until then.
      const turn = await send(session, holdSteer());
      expect(await send(session, STEER_TEXT, "steer")).toBe(turn);

      await events.until(isPendingList([{ delivery: "steer", text: STEER_TEXT }]));
      expect((await engine.pendingMessages(session)).map((message) => message.text)).toEqual([STEER_TEXT]);
      await events.until(isPendingList([]));
      expect((await engine.awaitTurn(turn)).status).toBe("completed");
      await events.until((event) => event.type === "turn.ended");

      const { items: stored } = await engine.transcript(session);
      expect(userItemsHolding(stored, STEER_TEXT).map((item) => item.turn)).toEqual([turn]);
      expect(addedItems(events.seen)).toEqual(stored);
      expect(stored.at(-1)).toMatchObject({ type: "assistant", turn, text: expect.stringContaining(STEER_TEXT) });
      expect(await engine.pendingMessages(session)).toEqual([]);
    } finally {
      await events.close();
    }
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
      // Twice what the steer may read: the second starts once the first is done, so the steer had its turn.
      await engine.pendingMessages(session);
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
      while (!(await Bun.file(`${inputRelease}.asked`).exists())) await Bun.sleep(10);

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
    const isAsked = (release: string) => Bun.file(`${release}.asked`).exists();
    const stoppedTurn = await send(session, revealSteer());
    await send(session, `${heldInput(lateRelease)}too late`, "steer");
    while (!(await isAsked(lateRelease))) await Bun.sleep(10);
    await engine.interrupt(session);
    expect(await engine.awaitTurn(stoppedTurn)).toEqual({ status: "interrupted" });

    const nextTurn = await send(session, revealSteer({ queuedMs: 1_000 }));
    // Released already: once Pi asked, it queues the steer
    await writeFile(nextRelease, "");
    await send(session, `${heldInput(nextRelease)}${STEER_TEXT}`, "steer");
    while (!(await isAsked(nextRelease))) await Bun.sleep(10);
    await writeFile(lateRelease, "");

    expect((await engine.awaitTurn(nextTurn)).status).toBe("completed");
    const { items } = await engine.transcript(session);
    expect(userItemsHolding(items, STEER_TEXT).map((item) => item.turn)).toEqual([nextTurn]);
    expect(userItemsHolding(items, "too late")).toEqual([]);
    expect(await engine.pendingMessages(session)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "an interrupt right as a queued turn starts stops that turn",
  async () => {
    const session = await newSession();
    // Repeated: the interrupt lands at a different step of the queued turn's start each time.
    for (let attempt = 0; attempt < 3; attempt++) {
      const firstTurn = await send(session, slowReply());
      const queuedTurn = await send(session, busyUntilAborted(), "queue");
      expect((await engine.awaitTurn(firstTurn)).status).toBe("completed");

      await engine.interrupt(session);
      expect(await engine.awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
      expect((await engine.getSession(session)).status).toBe("idle");
      expect(await engine.pendingMessages(session)).toEqual([]);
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

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  const { stdout } = await execFileAsync("pgrep", ["-f", root]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  expect(stdout.split("\n").filter((line) => line !== "")).toEqual([]);
});
