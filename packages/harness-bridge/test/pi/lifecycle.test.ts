// How a session outlives its Pi process and its service, and shares its file with other writers, on the fake Pi. The
// service is not the quiet one: it searches the real `/proc` for a terminal Pi holding the session.
import { expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { appendFile, mkdir, open, readFile, rename, rm, rmdir } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";

import type { SessionId } from "harness-bridge";

import {
  assistantTextsOf,
  completeTurn,
  EMPTY_AGENT,
  readEvents,
  rejectionOf,
  transcriptOf,
} from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { parseSessionFile } from "../../src/pi/sessionFile";
import { servicePaths } from "../../src/pi/wire/paths";
import {
  busyUntilAborted,
  failingTurn,
  FAKE_PI_REPLY_PREFIX,
  fakePiPrompt,
  revealConversation,
  streamedText,
} from "../support/fakePi";
import {
  appendTerminalExchange,
  commandLineOf,
  createFakeSession,
  findSessionFile,
  pidsMatching,
  sendText,
  startStandInPi,
  waitFor,
} from "../support/piSessions";
import { closeIdleProcess, replaceKilledService, usePi } from "../support/quietService";

const execFileAsync = promisify(execFile);
const TURN_TIMEOUT_MS = 30_000;
const PIPE_CAPACITY_BYTES = 64 * 1024;

const home = usePi({ service: "plain" });

async function newSession(): Promise<SessionId> {
  return createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
}

async function sendAndAwait(session: SessionId, text: string): Promise<string> {
  const turn = await completeTurn(home.engine, session, text);
  return (await assistantTextsOf(home.engine, session, turn)).join("\n");
}

function slowReply(): string {
  return fakePiPrompt(streamedText(["a slow", " reply", " that", " takes", " a while"], { pauseMs: 200 }));
}

async function isGone(pid: number): Promise<boolean> {
  return (await commandLineOf(pid)) === "";
}

const sessionFileOf = (session: SessionId) => findSessionFile(home.agentDir, session);

async function appendOtherWriterExchange(file: string, userText: string): Promise<string[]> {
  const { userId, answerId } = await appendTerminalExchange(file, userText, `terminal answer to ${userText}`);
  return [userId, answerId];
}

test(
  "an idle process closed on demand is replaced by a new one at the next send, with the conversation intact",
  async () => {
    const session = await newSession();
    expect(await sendAndAwait(session, "remember the word kumquat")).toContain("kumquat");
    const [firstPid] = await pidsMatching(session);
    expect(firstPid).toBeDefined();

    await closeIdleProcess(home, session);
    await waitFor(async () => isGone(firstPid!), "the idle Pi process ended");
    expect(await pidsMatching(session)).toEqual([]);

    expect(await sendAndAwait(session, revealConversation())).toContain("remember the word kumquat");
    const secondPids = await pidsMatching(session);
    expect(secondPids).toHaveLength(1);
    expect(secondPids[0]).not.toBe(firstPid!);
    expect((await home.engine.getSession(session)).status).toBe("idle");
  },
  TURN_TIMEOUT_MS,
);

test(
  "a killed Pi process ends its turn failed, drops what is pending, and a later send continues the session",
  async () => {
    const session = await newSession();
    const events = readEvents(home.engine.events({ session }));
    try {
      const busyTurn = await sendText(home.engine, session, busyUntilAborted());
      const queuedTurn = await sendText(home.engine, session, "queued behind the busy turn", "queue");
      await events.until((event) => event.type === "turn.started" && event.turn === busyTurn);

      await execFileAsync("pkill", ["-KILL", "-f", session]);
      const result = await home.engine.awaitTurn(busyTurn);
      expect(result).toMatchObject({ status: "failed", reason: "error" });
      expect(await events.until((event) => event.type === "turn.ended" && event.turn === busyTurn)).toMatchObject({
        result,
      });
      expect(await home.engine.awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
      expect(await home.engine.pendingMessages(session)).toEqual([]);
      expect((await home.engine.getSession(session)).status).toBe("failed");
      const items = await transcriptOf(home.engine, session);
      expect(items).toContainEqual(expect.objectContaining({ type: "notice", level: "error", turn: busyTurn }));

      expect(await sendAndAwait(session, "hello again")).toBe(`${FAKE_PI_REPLY_PREFIX}hello again`);
      expect((await home.engine.getSession(session)).status).toBe("idle");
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
    const events = readEvents(home.engine.events({ session }));
    const busyTurn = await sendText(home.engine, session, busyUntilAborted());
    const started = await events.until((event) => event.type === "turn.started" && event.turn === busyTurn);
    await events.close();

    await replaceKilledService(home);
    const resumed = readEvents(home.engine.events({ session }, started.cursor));
    try {
      const ended = await resumed.until((event) => event.type === "turn.ended");
      expect(ended).toMatchObject({ turn: busyTurn, result: { status: "failed", reason: "error" } });
      expect(await home.engine.awaitTurn(busyTurn)).toMatchObject({ status: "failed" });
      expect((await home.engine.getSession(session)).status).toBe("failed");

      expect(await sendAndAwait(session, "after the restart")).toBe(`${FAKE_PI_REPLY_PREFIX}after the restart`);
    } finally {
      await resumed.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "A turn whose end event was not stored when the service was killed is ended by the next service, without a notice when it completed",
  async () => {
    const session = await newSession();
    await sendAndAwait(session, "before the disk hangs");
    const logFile = join(servicePaths(home.stateDir).events, "sessions", `${session}.jsonl`);
    const storedLog = `${logFile}.stored`;
    await rename(logFile, storedLog);
    // Writing to a FIFO nobody reads waits forever
    await execFileAsync("mkfifo", [logFile]);
    const events = readEvents(home.engine.events({ session }));
    const endedTurn = await sendText(home.engine, session, "its end is not stored");
    const started = await events.until((event) => event.type === "turn.started" && event.turn === endedTurn);
    await events.until((event) => event.type === "turn.ended" && event.turn === endedTurn);
    const failedTurn = await sendText(home.engine, session, failingTurn("provider overloaded"));
    await events.until((event) => event.type === "turn.ended" && event.turn === failedTurn);
    const laterTurn = await sendText(home.engine, session, busyUntilAborted());
    await events.until((event) => event.type === "turn.started" && event.turn === laterTurn);
    await events.close();
    await rename(storedLog, logFile);

    await replaceKilledService(home);
    const resumed = readEvents(home.engine.events({ session }, started.cursor));
    try {
      await resumed.until((event) => event.type === "turn.ended" && event.turn === laterTurn);
      const ends = resumed.seen.flatMap((event) => (event.type === "turn.ended" ? [[event.turn, event.result]] : []));
      expect(ends).toMatchObject([
        [endedTurn, { status: "completed" }],
        [failedTurn, { status: "failed", message: "provider overloaded" }],
        [laterTurn, { status: "failed" }],
      ]);
      const items = await transcriptOf(home.engine, session);
      const noticedTurns = items.flatMap((item) => (item.type === "notice" ? [item.turn] : []));
      expect(noticedTurns).toEqual([failedTurn, laterTurn]);
    } finally {
      await resumed.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "A turn whose end event could not be written stays on record while later events are stored, and the next service ends it",
  async () => {
    const session = await newSession();
    await sendAndAwait(session, "before the writes fail");
    const { events: eventsDirectory } = servicePaths(home.stateDir);
    const logFile = join(eventsDirectory, "sessions", `${session}.jsonl`);
    const storedLog = `${logFile}.stored`;
    await rename(logFile, storedLog);
    // Appending to a directory fails
    await mkdir(logFile);
    const events = readEvents(home.engine.events({ session }));
    const turn = await sendText(home.engine, session, busyUntilAborted());
    const started = await events.until((event) => event.type === "turn.started" && event.turn === turn);
    await home.engine.interrupt(session);
    await home.engine.awaitTurn(turn);
    await events.close();
    const { log: serviceLog } = servicePaths(home.stateDir);
    const failedWriteCount = async () => (await readFile(serviceLog, "utf8")).split(`could not write ${logFile}`).length - 1;
    // At most two writes are under way or waiting, so after two more failures that of the end event is over
    for (const isPinned of [true, false]) {
      const countBefore = await failedWriteCount();
      await home.engine.pin(session, isPinned);
      await waitFor(async () => (await failedWriteCount()) > countBefore, "another failed write is reported");
    }
    await rmdir(logFile);
    await rename(storedLog, logFile);
    await home.engine.pin(session, true);
    await waitFor(async () => (await readFile(logFile, "utf8")).includes('"pinned":true'), "a later event is stored");
    expect(await readFile(logFile, "utf8")).not.toContain(turn);

    await replaceKilledService(home);
    const resumed = readEvents(home.engine.events({ session }, started.cursor));
    try {
      const ended = await resumed.until((event) => event.type === "turn.ended");
      expect(ended).toMatchObject({ turn, result: { status: "interrupted" } });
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
    const events = readEvents(home.engine.events({ session }));
    const busyTurn = await sendText(home.engine, session, busyUntilAborted());
    await events.until((event) => event.type === "turn.started" && event.turn === busyTurn);
    await sendText(home.engine, session, "queued behind the busy turn", "queue");
    const queued = await events.until((event) => event.type === "pending.updated" && event.pending.length === 1);
    await events.close();

    await replaceKilledService(home);
    const resumed = readEvents(home.engine.events({ session }, queued.cursor));
    try {
      await resumed.until((event) => event.type === "session.updated" && event.summary.status === "failed");
      const pendingLists = resumed.seen.flatMap((event) => (event.type === "pending.updated" ? [event.pending] : []));
      expect(pendingLists).toEqual([[]]);
      const items = await transcriptOf(home.engine, session);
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
    const standInPid = await startStandInPi({ piArguments: ["--session", file], workspace: home.workspace });
    try {
      const refusal = await rejectionOf(sendText(home.engine, session, "while the terminal holds it"));
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
      expect(refusal.message).toContain(String(standInPid));
      expect(refusal.message).toContain(home.workspace);
      expect((await home.engine.getSession(session)).status).toBe("idle");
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

    await appendOtherWriterExchange(file, "written by another writer");
    const items = await transcriptOf(home.engine, session);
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
    const events = readEvents(home.engine.events({ session }));
    try {
      const turn = await sendText(home.engine, session, slowReply());
      await events.until((event) => event.type === "turn.started" && event.turn === turn);
      const file = await sessionFileOf(session);
      const outsideIds = await appendOtherWriterExchange(file, "appended during the turn");
      expect((await home.engine.awaitTurn(turn)).status).toBe("completed");

      const notice = await events.until((event) => event.type === "item.added" && event.item.type === "notice");
      expect(notice).toMatchObject({ item: { level: "warning", turn } });
      const items = await transcriptOf(home.engine, session);
      expect(items).toContainEqual(expect.objectContaining({ type: "notice", level: "warning", turn }));
      expect((await assistantTextsOf(home.engine, session, turn)).join("")).toBe("a slow reply that takes a while");
      const entryIds = parseSessionFile(await readFile(file)).entries.map((entry) => entry.id);
      expect(entryIds).toEqual(expect.arrayContaining(outsideIds));
      expect(await sendAndAwait(session, "after the append")).toBe(`${FAKE_PI_REPLY_PREFIX}after the append`);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

async function recordedTurns(): Promise<unknown> {
  return JSON.parse(await readFile(join(home.stateDir, "running-turns.json"), "utf8"));
}

test(
  "an orderly stop stores the end of the turn it cuts off before the service is gone",
  async () => {
    const session = await newSession();
    await sendAndAwait(session, "before the disk is slow");
    const { events: eventsDirectory, socket } = servicePaths(home.stateDir);
    const logFile = join(eventsDirectory, "sessions", `${session}.jsonl`);
    const storedLog = `${logFile}.stored`;
    await rename(logFile, storedLog);
    // Writing to a FIFO waits until somebody reads it
    await execFileAsync("mkfifo", [logFile]);
    const events = readEvents(home.engine.events({ session }));
    const turn = await sendText(home.engine, session, busyUntilAborted());
    const started = await events.until((event) => event.type === "turn.started" && event.turn === turn);
    await events.close();

    const stopped = stopService(home.stateDir);
    await waitFor(async () => !existsSync(socket), "the service is stopping");
    const fifo = await open(logFile, "r+");
    try {
      await stopped;
      const { buffer, bytesRead } = await fifo.read(Buffer.alloc(PIPE_CAPACITY_BYTES));
      await appendFile(storedLog, buffer.subarray(0, bytesRead));
    } finally {
      await fifo.close();
    }
    await rename(storedLog, logFile);
    expect(await recordedTurns()).toEqual({});

    const resumed = readEvents(home.engine.events({ session }, started.cursor));
    try {
      await home.engine.pin(session, true);
      await resumed.until((event) => event.type === "session.updated" && event.summary.pinned);
      const endedTurns = resumed.seen.flatMap((event) => (event.type === "turn.ended" ? [event.turn] : []));
      expect(endedTurns).toEqual([turn]);
    } finally {
      await resumed.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a service start drops the recorded turn of a deleted session and leaves no log file of it",
  async () => {
    const session = await newSession();
    const events = readEvents(home.engine.events({ session }));
    const turn = await sendText(home.engine, session, busyUntilAborted());
    // The last event of a busy turn, so nothing writes the log after its removal below
    await events.until((event) => event.type === "item.added" && event.item.type === "user");
    await events.close();
    // As a kill leaves a deletion whose record of the turn was not rewritten
    const logFile = join(servicePaths(home.stateDir).events, "sessions", `${session}.jsonl`);
    await rm(await sessionFileOf(session));
    await rm(logFile);

    await replaceKilledService(home);
    // An orderly stop waits for every write
    await stopService(home.stateDir);

    expect(existsSync(logFile)).toBe(false);
    expect(await recordedTurns()).toEqual({});
  },
  TURN_TIMEOUT_MS,
);

test("after stopService no process of the test is left", async () => {
  await stopService(home.stateDir);
  expect(await pidsMatching(home.root)).toEqual([]);
});
