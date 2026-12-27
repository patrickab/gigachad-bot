// One plain turn of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: a
// created session listed before it ran, a turn through the service with its marker in the session file, its items
// live (also resumed from a cursor on a second connection) equal to the stored transcript, a message Pi handles
// without a run ending its turn, a Pi process exiting right after its last records, a turn whose Pi process is gone as
// the service looks for outside entries still ending and freeing its session, a send made as soon as `turn.ended` is
// seen (an extension makes the look for outside entries slow, so a session freed only after it fails), every event of a turn logged before
// its awaitTurn resolves (the service's marks reads held through a named pipe make that order deterministic), an entry
// an idle Pi appends while the service looks at another not counting as outside, and no process left after the service
// stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, open, readdir, readFile, rename, rm, writeFile, type FileHandle } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  Engine,
  EngineEvent,
  HarnessId,
  ModelId,
  RunUsage,
  SessionId,
  SessionSummary,
  TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { isLiveEvent } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { decodeTurnId } from "../../src/pi/ids";
import {
  askDialog,
  FAKE_PI_COMMANDS,
  FAKE_PI_MESSAGE_USAGE,
  FAKE_PI_MODEL,
  FAKE_PI_SECOND_MODEL,
  failingTurn,
  fakePiNativeCommand,
  fakePiPrompt,
  foldContext,
  reply,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

/** A Pi extension that ends its process instead of writing `agent_settled`, as when Pi dies while pruning after its answer. */
const EXIT_BEFORE_SETTLE_EXTENSION = `
export default function exitBeforeSettle() {
  const send = fakePiWire.send;
  fakePiWire.send = (line) => {
    if (line.includes('"type":"agent_settled"')) process.exit(1);
    send(line);
  };
}
`;

const execFileAsync = promisify(execFile);
type DialogRequested = Extract<EngineEvent, { type: "dialog.requested" }>;
/** The service's marks file in its state dir (`src/pi/marks.ts`); every session summary it announces reads it. */
const MARKS_FILE = "marks.json";
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "You are a test.", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const FINAL_ANSWER = "the final answer";
/** How long the run's usage may take to reach `onUsage` after the turn ended. */
const USAGE_REPORT_TIMEOUT_MS = 2000;
/** Large enough that Pi's last records are still unread in the pipe when its process exits. */
const LONG_ANSWER = "x".repeat(512 * 1024);
/** A Pi extension that ends its process right after Pi wrote `agent_settled`. */
const EXIT_AFTER_SETTLE_EXTENSION = `
export default function exitAfterSettle() {
  const send = fakePiWire.send;
  fakePiWire.send = (line) => {
    send(line);
    if (line.includes('"type":"agent_settled"')) process.exit(0);
  };
}
`;

/**
 * A Pi extension that answers no `get_entries` of its run and ends its process right after Pi wrote
 * `agent_settled`, so Pi is always gone before such a request is answered. Only for a run that fails: after any
 * other answer Pi waits for the service before it settles.
 */
const EXIT_WITH_ENTRIES_UNANSWERED_EXTENSION = `
export default function exitWithEntriesUnanswered() {
  let isRunning = false;
  const receive = fakePiWire.receive;
  fakePiWire.receive = (line) => {
    if (!isRunning || !line.includes('"type":"get_entries"')) receive(line);
  };
  const send = fakePiWire.send;
  fakePiWire.send = (line) => {
    if (line.includes('"type":"agent_start"')) isRunning = true;
    send(line);
    if (line.includes('"type":"agent_settled"')) process.exit(0);
  };
}
`;

/** A Pi extension that ends its process at the first `get_entries` request after `agent_settled`, unanswered. */
const EXIT_AT_ENTRIES_REQUEST_EXTENSION = `
export default function exitAtEntriesRequest() {
  let hasSettled = false;
  const send = fakePiWire.send;
  fakePiWire.send = (line) => {
    if (line.includes('"type":"agent_settled"')) hasSettled = true;
    send(line);
  };
  const receive = fakePiWire.receive;
  fakePiWire.receive = (line) => {
    if (hasSettled && line.includes('"type":"get_entries"')) process.exit(0);
    receive(line);
  };
}
`;

/** How long `SLOW_ENTRIES_EXTENSION` keeps `get_entries` from Pi: far longer than a client needs from an event to its send. */
const ENTRIES_DELAY_MS = 500;
/** A Pi extension that hands Pi every `get_entries` request late, so the look for outside entries after a turn takes long. */
const SLOW_ENTRIES_EXTENSION = `
export default function slowEntries() {
  const receive = fakePiWire.receive;
  fakePiWire.receive = (line) => {
    const isEntriesRequest = line.includes('"type":"get_entries"');
    if (!isEntriesRequest) return receive(line);
    setTimeout(() => receive(line), ${ENTRIES_DELAY_MS});
  };
}
`;

/** How long after its turn the extension below appends its entry: long enough for the look at turn end to be over. */
const IDLE_APPEND_DELAY_MS = 200;
/**
 * A Pi extension that appends an entry once idle after its first turn and another while the look for that one waits
 * for `get_entries`. Each of its processes adds its pid to `startsFile`.
 */
const appendDuringIdleLookExtension = (startsFile: string) => `
import { appendFileSync } from "node:fs";

export default function appendDuringIdleLook(pi) {
  appendFileSync(${JSON.stringify(startsFile)}, process.pid + "\\n");
  let isIdleLookAhead = false;
  const receive = fakePiWire.receive;
  fakePiWire.receive = (line) => {
    if (isIdleLookAhead && line.includes('"type":"get_entries"')) {
      isIdleLookAhead = false;
      pi.appendEntry("appended-during-look", {});
    }
    receive(line);
  };
  let hasAppended = false;
  pi.on("agent_settled", () => {
    if (hasAppended) return;
    hasAppended = true;
    setTimeout(() => {
      isIdleLookAhead = true;
      pi.appendEntry("appended-idle", {});
    }, ${IDLE_APPEND_DELAY_MS});
  });
}
`;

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
  await startQuietService({ agentDir, stateDir });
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

test("the session file of a git worktree lies in its main checkout's folder and names the worktree as its cwd", async () => {
  const worktree = join(root, "worktrees", "slot-1");
  await mkdir(worktree, { recursive: true });
  await writeFile(join(worktree, ".git"), `gitdir: ${workspace}/.git/worktrees/slot-1\n`);

  const created = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace: worktree });

  expect(created.workspace).toBe(worktree);
  const folder = join(agentDir, "sessions", `--${workspace.slice(1).replaceAll("/", "-")}--`);
  expect((await readdir(folder)).filter((name) => name.includes(created.id))).toHaveLength(1);
  await engine.deleteSession(created.id);
});

test("a created session is listed before it ran", async () => {
  session = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });

  const { items } = await engine.list();
  expect(items).toEqual([session]);
  expect(session).toMatchObject({ harness: PI_BARE, model: MODEL, workspace, status: "idle", harnessSessionId: session.id });
  expect((await engine.transcript(session.id)).items).toEqual([]);
});

test("a session created on a non-default model and level runs its first turn on them", async () => {
  const model = `${FAKE_PI_SECOND_MODEL.provider}/${FAKE_PI_SECOND_MODEL.id}` as ModelId;
  const created = await engine.createSession({ agent: AGENT, harness: PI_BARE, model, thinking: "high", workspace });

  const turn = await engine.send(created.id, { message: [{ type: "text", text: fakePiPrompt("hello", reply(FINAL_ANSWER)) }] });
  expect((await engine.awaitTurn(turn)).status).toBe("completed");

  expect(await engine.getSession(created.id)).toMatchObject({ model, thinking: "high" });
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
  const statuses = allScope.flatMap((event) => (event.type === "session.updated" ? [event.summary.status] : []));
  expect(statuses.indexOf("running")).toBeGreaterThanOrEqual(0);
  expect(statuses.indexOf("running")).toBeLessThan(statuses.indexOf("idle"));
  expect((await engine.getSession(session.id)).status).toBe("idle");

  await expectResumedOnSecondConnection(streamed.filter((event) => !isLiveEvent(event)));
});

test("a message Pi handles without a run ends its turn, and the session takes the next one", async () => {
  const sessionEvents = engine.events({ session: session.id })[Symbol.asyncIterator]();
  const command = `/${FAKE_PI_COMMANDS.turnless}`;

  const turn = await engine.send(session.id, { message: [{ type: "text", text: command }] });
  const result = await engine.awaitTurn(turn);
  const streamed = await collect(sessionEvents, isTurnEnded);

  expect(result.status).toBe("completed");
  expect(streamed.filter((event) => event.type === "turn.started")).toMatchObject([{ turn }]);
  expect(streamed.find(isTurnEnded)).toMatchObject({ turn, result });
  expect((await engine.getSession(session.id)).status).toBe("idle");

  const nextTurn = await engine.send(session.id, { message: [{ type: "text", text: fakePiPrompt("again", reply(FINAL_ANSWER)) }] });
  expect((await engine.awaitTurn(nextTurn)).status).toBe("completed");
});

test("the last records of a Pi process that exits at once are taken before its turn ends", async () => {
  const extension = join(root, "exitAfterSettle.mjs");
  await writeFile(extension, EXIT_AFTER_SETTLE_EXTENSION);
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  const exiting = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });

  const turn = await engine.send(exiting.id, { message: [{ type: "text", text: fakePiPrompt("long", reply(LONG_ANSWER)) }] });
  const result = await engine.awaitTurn(turn);

  expect(result.status).toBe("completed");
  const { items } = await engine.transcript(exiting.id);
  expect(items.at(-1)).toMatchObject({ type: "assistant", text: LONG_ANSWER, turn });
});

test("a turn whose Pi process exits after the answer, before it settled, ends by that answer for events and file alike", async () => {
  const extension = join(root, "exitBeforeSettle.mjs");
  await writeFile(extension, EXIT_BEFORE_SETTLE_EXTENSION);
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  const exiting = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });
  const events = engine.events({ session: exiting.id })[Symbol.asyncIterator]();

  const turn = await engine.send(exiting.id, { message: [{ type: "text", text: fakePiPrompt("answer", reply(FINAL_ANSWER)) }] });
  const streamed = await collect(events, isTurnEnded);

  expect(streamed.find(isTurnEnded)).toMatchObject({ turn, result: { status: "completed" } });
  expect((await engine.awaitTurn(turn)).status).toBe("completed");
});

test("a request of a Pi process gone before its entry was read is still announced and counted", async () => {
  const extension = join(root, "exitWithEntriesUnanswered.mjs");
  await writeFile(extension, EXIT_WITH_ENTRIES_UNANSWERED_EXTENSION);
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  const lastUsage = Promise.withResolvers<void>();
  let runOutputTokens = 0;
  const onUsage = (usage: RunUsage) => {
    runOutputTokens = usage.run.outputTokens;
    if (runOutputTokens === FAKE_PI_MESSAGE_USAGE.output) lastUsage.resolve();
    return "continue" as const;
  };
  const exiting = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace, hooks: { onUsage } });
  const events = engine.events({ session: exiting.id })[Symbol.asyncIterator]();

  const turn = await engine.send(exiting.id, { message: [{ type: "text", text: fakePiPrompt(failingTurn("overloaded")) }] });
  const result = await engine.awaitTurn(turn);
  const streamed = await collect(events, isTurnEnded);

  expect(result).toMatchObject({ status: "failed", message: "overloaded" });
  const { items: storedRequests } = await engine.modelRequests(exiting.id);
  const announcedRequests = streamed.flatMap((event) => (event.type === "model.request" ? [event.request] : []));
  expect(storedRequests).toHaveLength(1);
  expect(announcedRequests).toEqual(storedRequests);
  await Promise.race([lastUsage.promise, Bun.sleep(USAGE_REPORT_TIMEOUT_MS)]);
  expect(runOutputTokens).toBe(FAKE_PI_MESSAGE_USAGE.output);
});

test("a turn ends and frees its session when its Pi process is gone as the service looks for outside entries", async () => {
  const extension = join(root, "exitAtEntriesRequest.mjs");
  await writeFile(extension, EXIT_AT_ENTRIES_REQUEST_EXTENSION);
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  const exiting = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });

  const turn = await engine.send(exiting.id, { message: [{ type: "text", text: fakePiPrompt("first", reply(FINAL_ANSWER)) }] });
  expect((await engine.awaitTurn(turn)).status).toBe("completed");

  const nextTurn = await engine.send(exiting.id, { message: [{ type: "text", text: fakePiPrompt("next", reply(FINAL_ANSWER)) }] });
  expect(decodeTurnId(nextTurn).session).toBe(exiting.id);
  expect((await engine.awaitTurn(nextTurn)).status).toBe("completed");
});

test("a send made as soon as turn.ended is seen is accepted, however long the look for outside entries takes", async () => {
  const extension = join(root, "slowEntries.mjs");
  await writeFile(extension, SLOW_ENTRIES_EXTENSION);
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  const slow = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });
  const events = engine.events({ session: slow.id })[Symbol.asyncIterator]();

  await engine.send(slow.id, { message: [{ type: "text", text: fakePiPrompt("first", reply(FINAL_ANSWER)) }] });
  await collect(events, isTurnEnded);
  const nextTurn = await engine.send(slow.id, { message: [{ type: "text", text: fakePiPrompt("next", reply(FINAL_ANSWER)) }] });

  expect((await engine.awaitTurn(nextTurn)).status).toBe("completed");
});

test("an entry Pi appends while the idle look waits for its entries is not taken for another writer's", async () => {
  const extension = join(root, "appendDuringIdleLook.mjs");
  const startsFile = join(root, "appendDuringIdleLook.starts");
  await writeFile(extension, appendDuringIdleLookExtension(startsFile));
  const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
  const appending = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace });

  const turn = await engine.send(appending.id, { message: [{ type: "text", text: fakePiPrompt("first", reply(FINAL_ANSWER)) }] });
  await engine.awaitTurn(turn);
  const file = await sessionFileOf(appending.id);
  while (!(await readFile(file, "utf8")).includes("appended-during-look")) await Bun.sleep(10);
  const nextTurn = await engine.send(appending.id, { message: [{ type: "text", text: fakePiPrompt("next", reply(FINAL_ANSWER)) }] });
  await engine.awaitTurn(nextTurn);

  // A session behind its file is restarted for its next turn.
  expect((await readFile(startsFile, "utf8")).trim().split("\n")).toHaveLength(1);
});

test("awaitTurn asked after turn.ended still answers only once the session is announced", async () => {
  const announced = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });
  const events = engine.events({ session: announced.id })[Symbol.asyncIterator]();
  const dialog = { kind: "confirm", title: "Go on?", message: "The turn waits here." } as const;
  const turn = await engine.send(announced.id, { message: [{ type: "text", text: fakePiPrompt(askDialog(dialog)) }] });
  const requested = (await collect(events, (event) => event.type === "dialog.requested")).at(-1) as DialogRequested;
  const marksReads = await holdMarksReads();
  let hasTurnEndArrived = false;
  void collect(events, isTurnEnded).then(() => (hasTurnEndArrived = true));
  await engine.answerDialog(requested.request.requestId, { confirmed: true });
  // The read held once `turn.ended` arrived is the announcement of the session after the turn.
  while (true) {
    await marksReads.nextRead();
    await engine.harnesses();
    if (hasTurnEndArrived) break;
    await marksReads.letThrough();
  }

  let hasTurnResultArrived = false;
  const turnResult = engine.awaitTurn(turn).then((result) => {
    hasTurnResultArrived = true;
    return result;
  });
  // Reads the session file as an `awaitTurn` that does not wait would, so that one had answered by now.
  await engine.transcript(announced.id);
  const hasAnsweredBeforeAnnouncement = hasTurnResultArrived;
  await marksReads.release();

  expect(hasAnsweredBeforeAnnouncement).toBe(false);
  expect((await turnResult).status).toBe("completed");
});

test("a session stream opened when awaitTurn resolved yields nothing of that turn", async () => {
  const ordered = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });
  const earlierEvents = engine.events({ session: ordered.id })[Symbol.asyncIterator]();
  const dialog = { kind: "confirm", title: "Go on?", message: "The turn waits here." } as const;
  const earlierTurn = await engine.send(ordered.id, { message: [{ type: "text", text: fakePiPrompt(askDialog(dialog)) }] });
  const requested = (await collect(earlierEvents, (event) => event.type === "dialog.requested")).at(-1) as DialogRequested;
  const marksReads = await holdMarksReads();

  let hasTurnResultArrived = false;
  const turnResult = engine.awaitTurn(earlierTurn).then((result) => {
    hasTurnResultArrived = true;
    return result;
  });
  let hasTurnEndArrived = false;
  void collect(earlierEvents, isTurnEnded).then(() => (hasTurnEndArrived = true));
  await engine.answerDialog(requested.request.requestId, { confirmed: true });
  const laterStream = turnResult.then(() => openSessionStream(ordered.id));
  // A round trip takes in every frame the service sent before it: once `turn.ended` arrived, the read held is the
  // announcement of the session after the turn, and a turn result sent ahead of it has arrived too.
  while (true) {
    await marksReads.nextRead();
    await engine.harnesses();
    if (hasTurnEndArrived) break;
    await marksReads.letThrough();
  }
  if (hasTurnResultArrived) await laterStream;
  await marksReads.release();

  expect((await turnResult).status).toBe("completed");
  const laterEvents = await laterStream;
  const laterTurn = await engine.send(ordered.id, { message: [{ type: "text", text: fakePiPrompt("again", reply(FINAL_ANSWER)) }] });
  const streamed = await collect(laterEvents, isTurnEnded);
  const sessionUpdates = streamed.flatMap((event) => (event.type === "session.updated" ? [event.summary.status] : []));
  expect(sessionUpdates[0]).toBe("running");
  expect(streamed.filter((event) => "turn" in event && event.turn === earlierTurn)).toEqual([]);
  expect(streamed.find(isTurnEnded)).toMatchObject({ turn: laterTurn });
});

test("after stopService no process of the test is left", async () => {
  // An open engine whose hooks follow a session starts the stopped service again.
  await engine.close();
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

/** A session stream that receives every event appended from now on: a round trip after its call confirms it. */
async function openSessionStream(id: SessionId): Promise<AsyncIterator<EngineEvent>> {
  const events = engine.events({ session: id })[Symbol.asyncIterator]();
  await engine.harnesses();
  return events;
}

/** Holds the service's reads of its marks file one at a time; each read answers the marks the file held. */
type MarksReads = {
  /** Resolves once the service opened the marks file for the read held now. */
  nextRead(): Promise<void>;
  /** Answers the read held now and holds the next one. */
  letThrough(): Promise<void>;
  /** Answers the read held now; later reads find a regular file again. */
  release(): Promise<void>;
};

/** Makes the marks file a named pipe, so a read of it waits until the test writes the marks into the pipe. */
async function holdMarksReads(): Promise<MarksReads> {
  const marksFile = join(stateDir, MARKS_FILE);
  const marks = (await readFile(marksFile, "utf8").catch(() => undefined)) ?? "{}";
  let heldRead = await pipeInPlaceOf(marksFile);
  return {
    nextRead: async () => void (await heldRead.writer),
    letThrough: async () => {
      const answered = heldRead;
      heldRead = await pipeInPlaceOf(marksFile);
      await writeAndClose(await answered.writer, marks);
    },
    release: async () => {
      const marksCopy = `${marksFile}.copy`;
      await writeFile(marksCopy, marks);
      await rename(marksCopy, marksFile);
      await writeAndClose(await heldRead.writer, marks);
    },
  };
}

/** Puts a named pipe in place of `file`; its writing end opens once a reader opened the pipe. */
async function pipeInPlaceOf(file: string): Promise<{ writer: Promise<FileHandle> }> {
  const pipe = `${file}.pipe`;
  await execFileAsync("mkfifo", [pipe]);
  await rename(pipe, file);
  return { writer: open(file, "w") };
}

async function writeAndClose(handle: FileHandle, content: string): Promise<void> {
  await handle.write(content);
  await handle.close();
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

