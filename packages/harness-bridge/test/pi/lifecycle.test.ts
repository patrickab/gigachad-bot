import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { appendFile, mkdir, mkdtemp, readFile, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";

import { connectService, stopService } from "../../src/pi/client";
import { LIFECYCLE_METHODS } from "../../src/pi/wire/operations";
import {
  busyUntilAborted,
  FAKE_PI_MESSAGE_USAGE,
  FAKE_PI_MODEL,
  FAKE_PI_REPLY_PREFIX,
  fakePiNativeCommand,
  fakePiPrompt,
  revealConversation,
  streamedText,
} from "../support/fakePi";
import { readEvents } from "../../src/conformance/subject";
import { connectFakePi, createFakeSession, findSessionFile, sendText, waitFor } from "../support/piSessions";

const execFileAsync = promisify(execFile);
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const STAND_IN_CODE = "setInterval(() => {}, 1000)";

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-lifecycle-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectEngine();
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function connectEngine(): Promise<Engine> {
  return connectFakePi({ agentDir, stateDir });
}

async function newSession(): Promise<SessionId> {
  return createFakeSession(engine, { agent: AGENT, workspace });
}

function send(session: SessionId, text: string, delivery?: "queue"): Promise<TurnId> {
  return sendText(engine, session, text, delivery);
}

async function sendAndAwait(session: SessionId, text: string): Promise<string> {
  const turn = await send(session, text);
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
  const { items } = await engine.transcript(session);
  return assistantTexts(items, turn).join("\n");
}

function assistantTexts(items: readonly TranscriptItem[], turn: TurnId): string[] {
  return items.flatMap((item) => (item.type === "assistant" && item.turn === turn ? [item.text] : []));
}

function slowReply(): string {
  return fakePiPrompt(streamedText(["a slow", " reply", " that", " takes", " a while"], { pauseMs: 200 }));
}

async function pidsMatching(pattern: string): Promise<number[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", pattern]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "").map(Number);
}

async function isGone(pid: number): Promise<boolean> {
  const commandLine = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
  return commandLine === "";
}

async function replaceKilledService(): Promise<void> {
  const connection = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  const servicePid = connection.service.pid;
  await connection.close();
  process.kill(servicePid, "SIGKILL");
  await waitFor(async () => isGone(servicePid), "the service ended");
  await engine.close();
  engine = await connectEngine();
}

const sessionFileOf = (session: SessionId) => findSessionFile(agentDir, session);

async function entryIdsOf(file: string): Promise<string[]> {
  const lines = (await readFile(file, "utf8")).split("\n").filter((line) => line !== "");
  return lines.slice(1).map((line) => (JSON.parse(line) as { id: string }).id);
}

async function appendTerminalExchange(file: string, userText: string): Promise<string[]> {
  const parentId = (await entryIdsOf(file)).at(-1)!;
  const now = Date.now();
  const userId = crypto.randomUUID().slice(0, 8);
  const assistantId = crypto.randomUUID().slice(0, 8);
  const user = { role: "user", content: [{ type: "text", text: userText }], timestamp: now };
  const assistant = {
    role: "assistant",
    content: [{ type: "text", text: `terminal answer to ${userText}` }],
    usage: { ...FAKE_PI_MESSAGE_USAGE, cost: { total: 0 } },
    stopReason: "stop",
    provider: FAKE_PI_MODEL.provider,
    model: FAKE_PI_MODEL.id,
    timestamp: now + 1,
  };
  const timestamp = new Date(now).toISOString();
  const lines = [
    { type: "message", id: userId, parentId, timestamp, message: user },
    { type: "message", id: assistantId, parentId: userId, timestamp, message: assistant },
  ];
  await appendFile(file, lines.map((line) => `${JSON.stringify(line)}\n`).join(""));
  return [userId, assistantId];
}

async function rejectionOf(promise: Promise<unknown>): Promise<unknown> {
  return promise.then(
    () => null,
    (error: unknown) => error,
  );
}

test(
  "an idle process closed on demand is replaced by a new one at the next send, with the conversation intact",
  async () => {
    const session = await newSession();
    expect(await sendAndAwait(session, "remember the word kumquat")).toContain("kumquat");
    const [firstPid] = await pidsMatching(session);
    expect(firstPid).toBeDefined();

    const service = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
    try {
      await service.call(LIFECYCLE_METHODS.closeIdleProcess, { id: session });
    } finally {
      await service.close();
    }
    await waitFor(async () => isGone(firstPid!), "the idle Pi process ended");
    expect(await pidsMatching(session)).toEqual([]);

    expect(await sendAndAwait(session, revealConversation())).toContain("remember the word kumquat");
    const secondPids = await pidsMatching(session);
    expect(secondPids).toHaveLength(1);
    expect(secondPids[0]).not.toBe(firstPid!);
    expect((await engine.getSession(session)).status).toBe("idle");
  },
  TURN_TIMEOUT_MS,
);

test(
  "a killed Pi process ends its turn failed, drops what is pending, and a later send continues the session",
  async () => {
    const session = await newSession();
    const events = readEvents(engine.events({ session }));
    try {
      const busyTurn = await send(session, busyUntilAborted());
      const queuedTurn = await send(session, "queued behind the busy turn", "queue");
      await events.until((event) => event.type === "turn.started" && event.turn === busyTurn);

      await execFileAsync("pkill", ["-KILL", "-f", session]);
      const result = await engine.awaitTurn(busyTurn);
      expect(result).toMatchObject({ status: "failed", reason: "error" });
      expect(await events.until((event) => event.type === "turn.ended" && event.turn === busyTurn)).toMatchObject({
        result,
      });
      expect(await engine.awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
      expect(await engine.pendingMessages(session)).toEqual([]);
      expect((await engine.getSession(session)).status).toBe("failed");
      const { items } = await engine.transcript(session);
      expect(items).toContainEqual(expect.objectContaining({ type: "notice", level: "error", turn: busyTurn }));

      expect(await sendAndAwait(session, "hello again")).toBe(`${FAKE_PI_REPLY_PREFIX}hello again`);
      expect((await engine.getSession(session)).status).toBe("idle");
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "after a killed service a new client resuming from its cursor sees the running turn ended and continues",
  async () => {
    const session = await newSession();
    const events = readEvents(engine.events({ session }));
    const busyTurn = await send(session, busyUntilAborted());
    const started = await events.until((event) => event.type === "turn.started" && event.turn === busyTurn);
    await events.close();

    await replaceKilledService();
    const resumed = readEvents(engine.events({ session }, started.cursor));
    try {
      const ended = await resumed.until((event) => event.type === "turn.ended");
      expect(ended).toMatchObject({ turn: busyTurn, result: { status: "failed", reason: "error" } });
      expect(await engine.awaitTurn(busyTurn)).toMatchObject({ status: "failed" });
      expect((await engine.getSession(session)).status).toBe("failed");

      expect(await sendAndAwait(session, "after the restart")).toBe(`${FAKE_PI_REPLY_PREFIX}after the restart`);
    } finally {
      await resumed.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "After a crash the notice names lost messages and no pending one is announced",
  async () => {
    const session = await newSession();
    const events = readEvents(engine.events({ session }));
    const busyTurn = await send(session, busyUntilAborted());
    await events.until((event) => event.type === "turn.started" && event.turn === busyTurn);
    await send(session, "queued behind the busy turn", "queue");
    const queued = await events.until((event) => event.type === "pending.updated" && event.pending.length === 1);
    await events.close();

    await replaceKilledService();
    const resumed = readEvents(engine.events({ session }, queued.cursor));
    try {
      await resumed.until((event) => event.type === "session.updated" && event.summary.status === "failed");
      const pendingLists = resumed.seen.flatMap((event) => (event.type === "pending.updated" ? [event.pending] : []));
      expect(pendingLists).toEqual([[]]);
      const { items } = await engine.transcript(session);
      const notices = items.filter((item) => item.type === "notice");
      expect(notices).toEqual([expect.objectContaining({ level: "error", turn: busyTurn })]);
      expect(notices[0]!.text).toContain("any message the agent had not read yet was lost");
    } finally {
      await resumed.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "send on a session an orphaned terminal Pi holds rejects open_elsewhere naming it, and works once it exited",
  async () => {
    const session = await newSession();
    await sendAndAwait(session, "before the terminal");
    const file = await sessionFileOf(session);
    const standInDirectory = await mkdtemp(join(root, "stand-in-"));
    const piProgram = join(standInDirectory, "pi");
    await symlink(process.execPath, piProgram);
    // Started through a shell that exits at once: the stand-in is an orphan, no descendant of this test or the service.
    const { stdout } = await execFileAsync(
      "sh",
      ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", piProgram, "-e", STAND_IN_CODE, "--session", file],
      { cwd: workspace },
    );
    const standInPid = Number(stdout.trim());
    try {
      await waitFor(async () => !(await isGone(standInPid)), "the stand-in runs");

      const refusal = await rejectionOf(send(session, "while the terminal holds it"));
      expect(refusal).toBeInstanceOf(EngineError);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
      expect((refusal as EngineError).message).toContain(String(standInPid));
      expect((refusal as EngineError).message).toContain(workspace);
      expect((await engine.getSession(session)).status).toBe("idle");
    } finally {
      process.kill(standInPid, "SIGKILL");
    }
    await waitFor(async () => isGone(standInPid), "the stand-in ended");

    expect(await sendAndAwait(session, "after the terminal")).toBe(`${FAKE_PI_REPLY_PREFIX}after the terminal`);
  },
  TURN_TIMEOUT_MS,
);

test(
  "entries another writer appended while idle are in the transcript and known to the agent in the next turn",
  async () => {
    const session = await newSession();
    await sendAndAwait(session, "before the other writer");
    const file = await sessionFileOf(session);

    await appendTerminalExchange(file, "written by another writer");
    const { items } = await engine.transcript(session);
    const userTexts = items.flatMap((item) => (item.type === "user" ? item.content : []));
    expect(userTexts).toContainEqual({ type: "text", text: "written by another writer" });

    const revealed = await sendAndAwait(session, revealConversation());
    expect(revealed).toContain("before the other writer");
    expect(revealed).toContain("written by another writer");
  },
  TURN_TIMEOUT_MS,
);

test(
  "an append during a running turn gives a notice and keeps both writers' entries in the file",
  async () => {
    const session = await newSession();
    const events = readEvents(engine.events({ session }));
    try {
      const turn = await send(session, slowReply());
      await events.until((event) => event.type === "turn.started" && event.turn === turn);
      const file = await sessionFileOf(session);
      const outsideIds = await appendTerminalExchange(file, "appended during the turn");
      expect((await engine.awaitTurn(turn)).status).toBe("completed");

      const notice = await events.until((event) => event.type === "item.added" && event.item.type === "notice");
      expect(notice).toMatchObject({ item: { level: "warning", turn } });
      const { items } = await engine.transcript(session);
      expect(items).toContainEqual(expect.objectContaining({ type: "notice", level: "warning", turn }));
      expect(assistantTexts(items, turn).join("")).toBe("a slow reply that takes a while");
      const entryIds = await entryIdsOf(file);
      expect(entryIds).toEqual(expect.arrayContaining(outsideIds));
      expect(await sendAndAwait(session, "after the append")).toBe(`${FAKE_PI_REPLY_PREFIX}after the append`);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await pidsMatching(root)).toEqual([]);
});
