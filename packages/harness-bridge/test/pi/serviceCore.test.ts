// The Pi service itself and its client's connection: starting, replacing and stopping it, event logs, cursors and the
// socket.
import { afterAll, afterEach, describe, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync, statSync } from "node:fs";
import { mkdir, mkdtemp, open, readdir, readFile, rm, utimes, writeFile } from "node:fs/promises";
import { createConnection } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { Cursor, EngineEvent, HarnessId, ModelId, SessionId, SessionSummary, TurnId } from "harness-bridge";

import { EMPTY_AGENT, rejectionOf } from "../../src/conformance/subject";
import { connectService, stopService, type RunningServiceOnly, type ServiceClient } from "../../src/pi/client";
import { EventLog, FIRST_TAIL_BLOCK_BYTES, type LoggedEvent } from "../../src/pi/service/eventLog";
import { runService } from "../../src/pi/service/server";
import { SessionWriterLocks } from "../../src/pi/service/writerLock";
import {
  SESSION_METHODS,
  TURN_CONTROL_METHODS,
  type CreateSessionInput,
  type Delivery,
  type SendInput,
} from "../../src/pi/wire/operations";
import { servicePaths } from "../../src/pi/wire/paths";
import { PROTOCOL_VERSION, type EventScope } from "../../src/pi/wire/protocol";
import type { ServiceLaunch } from "../../src/pi/wire/serviceLaunch";
import { busyUntilAborted, FAKE_PI_MODEL, fakePiNativeCommand, revealSteer } from "../support/fakePi";
import { pidsMatching } from "../support/piSessions";
import { FAILURE, TEST_METHODS } from "./serviceCoreModule";
import { NEWER_METHOD } from "./serviceCoreNewerModule";

const execFileAsync = promisify(execFile);
const TEST_MODULE = join(import.meta.dir, "serviceCoreModule.ts");
const NEWER_TEST_MODULE = join(import.meta.dir, "serviceCoreNewerModule.ts");
const LONG_STATE_DIR_LENGTH = 200;
const SOCKET_PATH_LIMIT_BYTES = 108;
const TEARDOWN_TIMEOUT_MS = 60_000;
const EIGHT_DAYS_MS = 8 * 24 * 60 * 60 * 1000;
const SEQUENCE_BLOCK = 10;
const PATIENT_WAIT: RunningServiceOnly = { waitMs: 15_000 };

const root = await mkdtemp(join(tmpdir(), "pi-service-core-"));
const launchedStateDirs: string[] = [];
const openConnections: Promise<ServiceClient>[] = [];
let caseCount = 0;

async function newLaunch(stateDir?: string): Promise<ServiceLaunch> {
  const caseDirectory = join(root, `case-${++caseCount}`);
  const agentDir = join(caseDirectory, "agent");
  await mkdir(agentDir, { recursive: true });
  return { agentDir, stateDir: stateDir ?? join(caseDirectory, "state"), piCommand: ["true"], extraModules: [TEST_MODULE] };
}

const sharedLaunch = await newLaunch();

async function throwawayLaunch(stateDir?: string): Promise<ServiceLaunch> {
  const launch = await newLaunch(stateDir);
  launchedStateDirs.push(launch.stateDir);
  return launch;
}

function connect(launch: ServiceLaunch, runningServiceOnly?: RunningServiceOnly): Promise<ServiceClient> {
  const connection = connectService(launch, { runningServiceOnly });
  openConnections.push(connection);
  return connection;
}

function connectReplacingOutdatedSources(launch: ServiceLaunch): Promise<ServiceClient> {
  const connection = connectService(launch, { replaceOutdatedSources: true });
  openConnections.push(connection);
  return connection;
}

async function withExtraSource(launch: ServiceLaunch): Promise<{ launch: ServiceLaunch; source: string }> {
  const source = join(launch.agentDir, "extraSource.ts");
  await writeFile(source, "export default () => {};\n");
  return { launch: { ...launch, extraModules: [TEST_MODULE, source] }, source };
}

async function leaveStaleSocket(socketPath: string): Promise<void> {
  const listenAndDie = `require("node:net").createServer().listen(process.argv[1], () => process.kill(process.pid, "SIGKILL"))`;
  await execFileAsync(process.execPath, ["-e", listenAndDie, socketPath]).catch(() => {});
  if (!existsSync(socketPath)) throw new Error(`No stale socket was left at ${socketPath}`);
}

async function waitUntil(isReached: () => boolean): Promise<void> {
  while (!isReached()) await Bun.sleep(10);
}

function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

const sessionA = "session-a" as SessionId;
const sessionB = "session-b" as SessionId;
const AT = "2026-01-01T00:00:00.000Z";

function turnStarted(session: SessionId, turn: string): LoggedEvent {
  return { type: "turn.started", session, at: AT, turn: turn as TurnId };
}

function sessionUpdated(session: SessionId): LoggedEvent {
  return { type: "session.updated", session, at: AT, summary: { id: session } as SessionSummary };
}

function sessionDeleted(session: SessionId): LoggedEvent {
  return { type: "session.deleted", session, at: AT };
}

function append(connection: ServiceClient, ...events: LoggedEvent[]): Promise<null> {
  return connection.call(TEST_METHODS.append, { events });
}

function iterate(connection: ServiceClient, scope: EventScope, from?: Cursor): AsyncIterator<EngineEvent> {
  return connection.events(scope, from)[Symbol.asyncIterator]();
}

async function take(iterator: AsyncIterator<EngineEvent>, count: number): Promise<EngineEvent[]> {
  const events: EngineEvent[] = [];
  while (events.length < count) {
    const next = await iterator.next();
    if (next.done) throw new Error(`The iteration ended after ${events.length} of ${count} events`);
    events.push(next.value);
  }
  return events;
}

function identify(event: EngineEvent): string {
  return `${event.type} ${event.session}${"turn" in event ? ` ${event.turn}` : ""}`;
}

async function createFakePiSession(connection: ServiceClient, workspace: string): Promise<SessionId> {
  const input: CreateSessionInput = {
    agent: EMPTY_AGENT,
    harness: "pi-bare" as HarnessId,
    model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
    workspace,
  };
  return (await connection.call(SESSION_METHODS.createSession, input)).id;
}

function sendTurn(connection: ServiceClient, id: SessionId, text: string, delivery: Delivery): Promise<TurnId> {
  const input: SendInput = { id, text, images: [], delivery };
  return connection.call(TURN_CONTROL_METHODS.send, input);
}

// A timed-out test leaves connections starting, whose service listens too late for `stopService` to find it.
afterEach(async () => {
  const connections = await Promise.allSettled(openConnections.splice(0));
  await Promise.all(connections.map((outcome) => (outcome.status === "fulfilled" ? outcome.value.close() : null)));
  await Promise.all(launchedStateDirs.splice(0).map((stateDir) => stopService(stateDir)));
}, TEARDOWN_TIMEOUT_MS);

afterAll(async () => {
  await stopService(sharedLaunch.stateDir);
  expect(await pidsMatching(root)).toEqual([]);
});

describe("session writer lock", () => {
  test("writers of one session run one after another, other sessions alongside, a failure releases", async () => {
    const locks = new SessionWriterLocks(["pi"], join(root, "own-writes.json"));
    const log: string[] = [];
    let finishFirst!: () => void;
    const firstMayFinish = new Promise<void>((resolve) => (finishFirst = resolve));

    const first = locks.withWriter(sessionA, async () => {
      log.push("a1 start");
      await firstMayFinish;
      log.push("a1 end");
      throw new Error("a1 failed");
    });
    const second = locks.withWriter(sessionA, () => log.push("a2 start"));
    const other = locks.withWriter(sessionB, () => log.push("b1 start"));
    await other;
    finishFirst();

    expect(await first.catch((error: Error) => error.message)).toBe("a1 failed");
    await second;
    expect(log).toEqual(["a1 start", "b1 start", "a1 end", "a2 start"]);
  });
});

describe("event log", () => {
  test("A resume from a cursor near the end, from before the first record and across a block border delivers the same records as reading the whole log", async () => {
    const log = EventLog.open(join(root, "tail-read-events"));
    const scope = { session: sessionA };
    const cursors = [log.currentCursor(scope)];
    const appended: string[] = [];
    // Records of several sizes, one larger than two blocks, with characters of more than one byte
    const textLengths = [10, 30_000, 2 * FIRST_TAIL_BLOCK_BYTES, 30_000, 30_000, 10, 10];
    for (const [index, length] of textLengths.entries()) {
      const turn = `${index}-${"ä".repeat(length / 2)}`;
      log.append(turnStarted(sessionA, turn));
      appended.push(turn);
      cursors.push(log.currentCursor(scope));
    }
    await log.allWritesDone();

    const resumedTurns = cursors.map((cursor) => {
      const turns: string[] = [];
      log.subscribe(scope, cursor, (event) => turns.push((event as { turn: string }).turn))();
      return turns;
    });

    expect(resumedTurns).toEqual(cursors.map((_, index) => appended.slice(index)));
  });

  test("A log opened again after a kill numbers its events above all used ones, also past its first number block", async () => {
    const directory = join(root, "reserved-numbers-events");
    const log = EventLog.open(directory, SEQUENCE_BLOCK);
    const scope = { session: sessionA };
    // Past half a block, so the next one is reserved; then past the end of the first
    for (let turn = 1; turn <= SEQUENCE_BLOCK; turn++) {
      log.append(turnStarted(sessionA, `${turn}`));
      if (turn > SEQUENCE_BLOCK / 2) await log.allWritesDone();
    }
    log.append(turnStarted(sessionA, "past the first block"));
    const cursor = log.currentCursor(scope);
    await log.allWritesDone();

    const reopened = EventLog.open(directory, SEQUENCE_BLOCK);
    reopened.append(turnStarted(sessionA, "after the kill"));
    const replayed: EngineEvent[] = [];
    reopened.subscribe(scope, cursor, (event) => replayed.push(event))();

    expect(replayed.map(identify)).toEqual(["turn.started session-a after the kill"]);
  });

  test("A log that cannot reserve its next number block refuses events once the block is used up", async () => {
    const directory = join(root, "unreserved-numbers-events");
    const log = EventLog.open(directory, SEQUENCE_BLOCK);
    // Renaming a file onto a directory fails
    await rm(join(directory, "sequence"));
    await mkdir(join(directory, "sequence"));
    for (let turn = 1; turn <= SEQUENCE_BLOCK; turn++) {
      log.append(turnStarted(sessionA, `${turn}`));
      await log.allWritesDone();
    }

    expect(() => log.append(turnStarted(sessionA, "one too many"))).toThrow("no number left");
    await log.allWritesDone();
  });

  test("All writes are done only once a session deleted during the write of its single record has no log file", async () => {
    const directory = join(root, "deleted-while-storing-events");
    const log = EventLog.open(directory);
    const sessions = Array.from({ length: 50 }, (_, index) => `session-${index}` as SessionId);
    for (const session of sessions) {
      log.append(turnStarted(session, "1"));
      log.append(sessionDeleted(session));
    }
    await log.allWritesDone();

    expect(await readdir(join(directory, "sessions"))).toEqual([]);
  });

  test("A deleted session leaves no log file, also when its records were still waiting, and one appended later is stored", async () => {
    const directory = join(root, "deleted-events");
    const log = EventLog.open(directory);
    const cursor = log.currentCursor({ session: sessionA });
    log.append(turnStarted(sessionA, "1"));
    log.append(turnStarted(sessionA, "2"));
    log.append(sessionDeleted(sessionA));
    const replayed: EngineEvent[] = [];
    log.subscribe({ session: sessionA }, cursor, (event) => replayed.push(event))();
    await log.allWritesDone();

    expect(replayed).toEqual([]);
    expect(await readdir(join(directory, "sessions"))).toEqual([]);
    log.append(turnStarted(sessionA, "3"));
    await log.allWritesDone();
    log.subscribe({ session: sessionA }, cursor, (event) => replayed.push(event))();
    expect(replayed.map(identify)).toEqual(["turn.started session-a 3"]);
  });

  test("An event whose write failed is answered as not stored, also when a later one of the session is stored", async () => {
    const directory = join(root, "failed-write-events");
    const log = EventLog.open(directory);
    const cursor = log.currentCursor({ session: sessionA });
    const logFile = join(directory, "sessions", `${sessionA}.jsonl`);
    await mkdir(logFile);
    const firstStored = log.append(turnStarted(sessionA, "1"));
    await log.allWritesDone();
    await rm(logFile, { recursive: true });
    const isSecondStored = await log.append(turnStarted(sessionA, "2"));
    const isFirstStored = await firstStored;

    const replayed: EngineEvent[] = [];
    EventLog.open(directory).subscribe({ session: sessionA }, cursor, (event) => replayed.push(event))();
    expect([isFirstStored, isSecondStored]).toEqual([false, true]);
    expect(replayed.map(identify)).toEqual(["turn.started session-a 2"]);
  });
});

describe("Pi service core", () => {
  test("A service start removes the logs of sessions idle for 7 days, one begun before removal first ran included, keeps a recently written one, and a resume from a removed cursor answers cursor_expired while later events are delivered", async () => {
    const launch = await throwawayLaunch();
    const logs = join(servicePaths(launch.stateDir).events, "sessions");
    const makeIdle = (session: string) => {
      const eightDaysAgo = new Date(Date.now() - EIGHT_DAYS_MS);
      return utimes(join(logs, `${session}.jsonl`), eightDaysAgo, eightDaysAgo);
    };
    const [old, idle, fresh] = ["old", "idle", "fresh"] as SessionId[];
    await mkdir(launch.stateDir);
    const logBeforeStart = EventLog.open(servicePaths(launch.stateDir).events);
    logBeforeStart.append(turnStarted(old!, "1"));
    await logBeforeStart.allWritesDone();
    await makeIdle(old!);
    // A crash tore its first record, so it holds no sequence number
    await writeFile(join(logs, "torn.jsonl"), '{"seq');
    await makeIdle("torn");

    const first = await connect(launch);
    await append(first, turnStarted(idle!, "1"));
    const removedCursor = await first.call(SESSION_METHODS.currentCursor, { id: idle });
    await append(first, turnStarted(idle!, "2"), turnStarted(fresh!, "1"));
    await stopService(launch.stateDir);
    await makeIdle(idle!);
    const second = await connect(launch);

    expect((await readdir(logs)).sort()).toEqual(["fresh.jsonl"]);
    expect(await readFile(join(servicePaths(launch.stateDir).events, "removed-up-to"), "utf8")).toMatch(/^\d+$/);
    const resumed = take(iterate(second, { session: idle! }, removedCursor), 1);
    expect((await rejectionOf(resumed)).code).toBe("cursor_expired");
    const cursor = await second.call(SESSION_METHODS.currentCursor, { id: idle });
    await append(second, turnStarted(idle!, "3"));
    const [later] = await take(iterate(second, { session: idle! }, cursor), 1);
    expect(identify(later!)).toBe("turn.started idle 3");
  });

  test("While a session's log file accepts no write, its events are delivered and replayed in order, and an orderly stop stores them all", async () => {
    const launch = await throwawayLaunch();
    const scope = { session: sessionA };
    const logFile = join(servicePaths(launch.stateDir).events, "sessions", `${sessionA}.jsonl`);
    const first = await connect(launch);
    const start = await first.call(SESSION_METHODS.currentCursor, { id: sessionA });
    // Opening a FIFO for writing blocks until someone opens it for reading
    await execFileAsync("mkfifo", [logFile]);
    const live = iterate(first, scope);
    for (const turn of ["1", "2", "3"]) await append(first, turnStarted(sessionA, turn));
    const delivered = await take(live, 3);
    const resumer = iterate(first, scope, start);
    const resumed = await take(resumer, 3);
    await append(first, turnStarted(sessionA, "4"));
    const [next] = await take(resumer, 1);

    const pipe = await open(logFile, "r+");
    await stopService(launch.stateDir);
    const { buffer, bytesRead } = await pipe.read(Buffer.alloc(FIRST_TAIL_BLOCK_BYTES));
    await pipe.close();
    await rm(logFile);
    await writeFile(logFile, buffer.subarray(0, bytesRead));
    const replayed = await take(iterate(await connect(launch), scope, start), 4);

    const expected = ["1", "2", "3", "4"].map((turn) => `turn.started session-a ${turn}`);
    expect(delivered.map(identify)).toEqual(expected.slice(0, 3));
    expect([...resumed, next!].map(identify)).toEqual(expected);
    expect(replayed.map(identify)).toEqual(expected);
  });

  test("two connections reach one service and the second starts none", async () => {
    const first = await connect(sharedLaunch);
    const second = await connect(sharedLaunch);

    expect(second.service.pid).toBe(first.service.pid);
    expect(await pidsMatching(sharedLaunch.stateDir)).toEqual([first.service.pid]);
  });

  test("a start race leaves only the service both connections reach, and neither it nor its socket after its stop", async () => {
    const launch = await throwawayLaunch();
    const [first, second] = await Promise.all([connect(launch), connect(launch)]);

    expect(second.service.pid).toBe(first.service.pid);
    expect(await pidsMatching(launch.stateDir)).toEqual([first.service.pid]);
    await stopService(launch.stateDir);
    expect(await pidsMatching(launch.stateDir)).toEqual([]);
    expect(isProcessAlive(first.service.pid)).toBe(false);
    expect(existsSync(servicePaths(launch.stateDir).socket)).toBe(false);
  });

  test("concurrent starts over a stale socket file give exactly one serving service", async () => {
    const { agentDir, stateDir, piCommand } = await newLaunch();
    await mkdir(stateDir);
    await leaveStaleSocket(servicePaths(stateDir).socket);
    const start = () => runService({ agentDir, stateDir, piCommand }, [], PROTOCOL_VERSION);

    const outcomes = await Promise.all([start(), start(), start(), start()]);
    const serving = outcomes.filter((outcome) => outcome !== "already_running");
    await Promise.all(serving.map((service) => service.stop()));

    expect(serving.length).toBe(1);
  });

  test("a client that starts a service while the previous one shuts down gets the new one, whose socket stays", async () => {
    const launch = await throwawayLaunch();
    const { socket, log } = servicePaths(launch.stateDir);
    const mayFinishStop = join(launch.agentDir, "may-finish-stop");
    const previous = await connect(launch);
    await previous.call(TEST_METHODS.holdStop, { untilFileExists: mayFinishStop });
    const previousStopped = stopService(launch.stateDir);
    await waitUntil(() => !existsSync(socket));
    const logSizeAtStart = statSync(log).size;

    const starting = connect(launch);
    const hasStartedServiceReported = () => statSync(log).size > logSizeAtStart;
    await waitUntil(hasStartedServiceReported);
    const isServedDuringShutdown = existsSync(socket);
    await writeFile(mayFinishStop, "");
    await previousStopped;
    const next = await starting;

    expect(isServedDuringShutdown).toBe(false);
    expect(next.service.pid).not.toBe(previous.service.pid);
    expect(existsSync(socket)).toBe(true);
    expect(await next.call(TEST_METHODS.echo, "served")).toBe("served");
    expect(await pidsMatching(launch.stateDir)).toEqual([next.service.pid]);
  });

  test("a method's EngineError arrives with every field", async () => {
    const connection = await connect(sharedLaunch);

    const error = await rejectionOf(connection.call(TEST_METHODS.fail, null));

    expect({ ...error, message: error.message }).toEqual({ ...FAILURE, message: FAILURE.message });
  });

  test("events appended while a client is gone are read from its earlier cursor, in order, each once", async () => {
    const before = await connect(sharedLaunch);
    const live = iterate(before, { session: sessionA });
    await append(before, turnStarted(sessionA, "1"));
    const [first] = await take(live, 1);
    await before.close();

    const meanwhile = await connect(sharedLaunch);
    await append(meanwhile, turnStarted(sessionA, "2"), turnStarted(sessionA, "3"), turnStarted(sessionA, "4"));
    await meanwhile.close();

    const resumer = await connect(sharedLaunch);
    const resumed = iterate(resumer, { session: sessionA }, first!.cursor);
    const missed = await take(resumed, 3);
    const appender = await connect(sharedLaunch);
    await append(appender, turnStarted(sessionA, "5"));
    const [next] = await take(resumed, 1);

    expect([...missed, next!].map(identify)).toEqual([2, 3, 4, 5].map((turn) => `turn.started session-a ${turn}`));
  });

  test("a session cursor resumes only its session; the all scope carries session.updated / deleted, dialog.requested / ended only", async () => {
    const connection = await connect(sharedLaunch);
    const allScope = iterate(connection, { all: true });
    const sessionScope = iterate(connection, { session: sessionA });
    await append(connection, turnStarted(sessionA, "1"), sessionUpdated(sessionA));
    await append(connection, turnStarted(sessionB, "2"), sessionDeleted(sessionB));

    const allEvents = await take(allScope, 2);
    const [firstOfA] = await take(sessionScope, 2);
    const resumedA = await take(iterate(connection, { session: sessionA }, firstOfA!.cursor), 1);

    expect(allEvents.map(identify)).toEqual(["session.updated session-a", "session.deleted session-b"]);
    expect(resumedA.map(identify)).toEqual(["session.updated session-a"]);
  });

  test("a cursor of the other scope kind or another session rejects invalid_input", async () => {
    const connection = await connect(sharedLaunch);
    const allScope = iterate(connection, { all: true });
    const sessionScope = iterate(connection, { session: sessionA });
    await append(connection, sessionUpdated(sessionA));
    const [allEvent] = await take(allScope, 1);
    const [sessionEvent] = await take(sessionScope, 1);

    const misusedCursors = [
      iterate(connection, { session: sessionA }, allEvent!.cursor).next(),
      iterate(connection, { all: true }, sessionEvent!.cursor).next(),
      iterate(connection, { session: sessionB }, sessionEvent!.cursor).next(),
      iterate(connection, { all: true }, "not a cursor" as Cursor).next(),
    ];

    const codes = await Promise.all(misusedCursors.map(async (next) => (await rejectionOf(next)).code));
    expect(codes).toEqual(["invalid_input", "invalid_input", "invalid_input", "invalid_input"]);
  });

  test("a cursor survives a service restart; one of another event log rejects cursor_expired", async () => {
    const launch = await throwawayLaunch();
    const beforeRestart = await connect(launch);
    const live = iterate(beforeRestart, { session: sessionA });
    await append(beforeRestart, turnStarted(sessionA, "1"));
    const [first] = await take(live, 1);
    await stopService(launch.stateDir);

    const afterRestart = await connect(launch);
    const resumed = iterate(afterRestart, { session: sessionA }, first!.cursor);
    await append(afterRestart, turnStarted(sessionA, "2"));
    const [next] = await take(resumed, 1);
    const otherService = await connect(sharedLaunch);
    const foreignCursor = await rejectionOf(iterate(otherService, { session: sessionA }, first!.cursor).next());

    expect(afterRestart.service.pid).not.toBe(beforeRestart.service.pid);
    expect(identify(next!)).toBe("turn.started session-a 2");
    expect(foreignCursor.code).toBe("cursor_expired");
  });

  test("closing a connection ends its open iteration and leaves the service running", async () => {
    const connection = await connect(sharedLaunch);
    const pendingEvent = iterate(connection, { all: true }).next();

    await connection.close();

    expect(await pendingEvent).toEqual({ done: true, value: undefined });
    const other = await connect(sharedLaunch);
    expect(other.service.pid).toBe(connection.service.pid);
  });

  test("an iteration its consumer left is done, though later events had already arrived", async () => {
    const connection = await connect(sharedLaunch);
    const left = iterate(connection, { session: sessionA });
    const witness = iterate(connection, { session: sessionA });
    await append(connection, turnStarted(sessionA, "1"), turnStarted(sessionA, "2"));
    await take(left, 1);
    await take(witness, 2);

    await left.return?.();

    expect(await left.next()).toEqual({ done: true, value: undefined });
  });

  test("a newer client replaces an older idle service", async () => {
    const launch = await throwawayLaunch();
    const older = await connect({ ...launch, protocolVersion: PROTOCOL_VERSION - 1 });

    const newer = await connect(launch);

    expect(older.service.protocolVersion).toBe(PROTOCOL_VERSION - 1);
    expect(newer.service.protocolVersion).toBe(PROTOCOL_VERSION);
    expect(newer.service.pid).not.toBe(older.service.pid);
    expect(isProcessAlive(older.service.pid)).toBe(false);
  });

  test("a client on an older busy service moves to a newer one once it is idle", async () => {
    const launch = await throwawayLaunch();
    const older = await connect({ ...launch, protocolVersion: PROTOCOL_VERSION - 1 });
    await older.call(TEST_METHODS.setBusy, { busy: true });
    const newer = await connect({ ...launch, extraModules: [TEST_MODULE, NEWER_TEST_MODULE] });
    const alsoWaiting = await connect({ ...launch, extraModules: [TEST_MODULE, NEWER_TEST_MODULE] });
    const openIterationEnd = rejectionOf(iterate(newer, { all: true }).next());

    const whileBusy = await rejectionOf(newer.call(NEWER_METHOD, null));
    const serviceWhileBusy = newer.service.pid;
    await older.call(TEST_METHODS.setBusy, { busy: false });
    const onceIdle = await newer.call(NEWER_METHOD, null);
    const alsoWaitingAnswers = [await alsoWaiting.call(NEWER_METHOD, null), await alsoWaiting.call(TEST_METHODS.echo, "echo")];

    expect(whileBusy.code).toBe("outdated");
    expect(serviceWhileBusy).toBe(older.service.pid);
    expect(onceIdle).toBe("answered by the newer service");
    expect(alsoWaitingAnswers).toEqual(["answered by the newer service", "echo"]);
    expect(alsoWaiting.service.pid).toBe(newer.service.pid);
    expect(newer.service.protocolVersion).toBe(PROTOCOL_VERSION);
    expect(isProcessAlive(older.service.pid)).toBe(false);
    expect((await openIterationEnd).code).toBe("unavailable");
  });

  test("an idle service started from other sources is replaced only with the option, one from the same sources stays", async () => {
    const launch = await throwawayLaunch();
    const { launch: otherSourcesLaunch } = await withExtraSource(launch);
    const first = await connect(otherSourcesLaunch);

    const withoutOption = await connect(launch);
    const withOption = await connectReplacingOutdatedSources(launch);
    const again = await connectReplacingOutdatedSources(launch);

    expect(withoutOption.service.pid).toBe(first.service.pid);
    expect(withOption.service.pid).not.toBe(first.service.pid);
    expect(isProcessAlive(first.service.pid)).toBe(false);
    expect(again.service.pid).toBe(withOption.service.pid);
  });

  test("a service started from other sources is kept while its turn runs and replaced by a connect after it", async () => {
    const launch = { ...(await throwawayLaunch()), piCommand: fakePiNativeCommand() };
    const { launch: otherSourcesLaunch } = await withExtraSource(launch);
    const first = await connect(otherSourcesLaunch);
    const session = await createFakePiSession(first, launch.agentDir);
    const turn = await sendTurn(first, session, revealSteer(), "send");

    const duringTurn = await connectReplacingOutdatedSources(launch);
    await sendTurn(first, session, "finish the turn", "steer");
    const turnResult = await first.call(TURN_CONTROL_METHODS.awaitTurn, { turn });
    const afterTurn = await connectReplacingOutdatedSources(launch);

    expect(duringTurn.service.pid).toBe(first.service.pid);
    expect(turnResult.status).toBe("completed");
    expect(afterTurn.service.pid).not.toBe(first.service.pid);
  });

  test("a client whose own sources are no longer those on disk keeps an idle service with another fingerprint", async () => {
    const { launch, source } = await withExtraSource(await throwawayLaunch());
    const beforeChange = await connectReplacingOutdatedSources(launch);
    await writeFile(source, "export default () => {}; // changed\n");
    await stopService(launch.stateDir);

    const startedByOutdatedClient = await connectReplacingOutdatedSources(launch);
    const again = await connectReplacingOutdatedSources(launch);
    await stopService(launch.stateDir);
    const olderProtocol = await connect({ ...launch, protocolVersion: PROTOCOL_VERSION - 1 });
    const onOlderProtocol = await connectReplacingOutdatedSources(launch);

    expect(startedByOutdatedClient.service.sourceFingerprint).not.toBe(beforeChange.service.sourceFingerprint);
    expect(again.service.pid).toBe(startedByOutdatedClient.service.pid);
    expect(onOlderProtocol.service.pid).toBe(olderProtocol.service.pid);
  });

  test("A running turn and a held message each keep the service from being replaced", async () => {
    const launch = { ...(await throwawayLaunch()), piCommand: fakePiNativeCommand() };
    const older = await connect({ ...launch, protocolVersion: PROTOCOL_VERSION - 1 });
    const session = await createFakePiSession(older, launch.agentDir);
    const runningTurn = await sendTurn(older, session, revealSteer(), "send");
    const newer = await connect({ ...launch, extraModules: [TEST_MODULE, NEWER_TEST_MODULE] });

    const whileTurnRuns = await rejectionOf(newer.call(NEWER_METHOD, null));
    const heldTurn = await sendTurn(older, session, busyUntilAborted(), "queue");
    const whileMessageIsHeld = await rejectionOf(newer.call(NEWER_METHOD, null));
    await sendTurn(older, session, "finish the running turn", "steer");
    const runningTurnResult = await older.call(TURN_CONTROL_METHODS.awaitTurn, { turn: runningTurn });
    const afterRunningTurn = await rejectionOf(newer.call(NEWER_METHOD, null));
    const heldTurnResult = older.call(TURN_CONTROL_METHODS.awaitTurn, { turn: heldTurn });
    await older.call(TURN_CONTROL_METHODS.interrupt, { id: session });

    expect(whileTurnRuns.code).toBe("outdated");
    expect(whileMessageIsHeld.code).toBe("outdated");
    expect(runningTurnResult.status).toBe("completed");
    expect(afterRunningTurn.code).toBe("outdated");
    expect(await heldTurnResult).toEqual({ status: "interrupted" });
    expect(await newer.call(NEWER_METHOD, null)).toBe("answered by the newer service");
    expect(newer.service.pid).not.toBe(older.service.pid);
  });

  test("a client of running services only starts none, and reaches one another client starts within its wait", async () => {
    const launch = await throwawayLaunch();

    const withoutService = await rejectionOf(connect(launch, { waitMs: 200 }));
    const processesAfterWait = await pidsMatching(launch.stateDir);
    const waiting = connect(launch, PATIENT_WAIT);
    const starter = await connect(launch);
    const user = await waiting;
    const firstPid = user.service.pid;
    await stopService(launch.stateDir);
    const waitingCall = user.call(TEST_METHODS.echo, "back");
    const restarted = await connect(launch);

    expect(withoutService.code).toBe("unavailable");
    expect(processesAfterWait).toEqual([]);
    expect(firstPid).toBe(starter.service.pid);
    expect(await waitingCall).toBe("back");
    expect(user.service.pid).toBe(restarted.service.pid);
  });

  test("a client of running services only starts none after the service stopped", async () => {
    const launch = await throwawayLaunch();
    await connect(launch);
    const user = await connect(launch, { waitMs: 200 });
    await stopService(launch.stateDir);

    const afterStop = await rejectionOf(user.call(TEST_METHODS.echo, "gone"));

    expect(afterStop.code).toBe("unavailable");
    expect(await pidsMatching(launch.stateDir)).toEqual([]);
  });

  test("a client of running services only uses an older idle service as it is, also after a reconnect", async () => {
    const launch = await throwawayLaunch();
    const olderLaunch = { ...launch, protocolVersion: PROTOCOL_VERSION - 1 };
    const newerLaunch = { ...launch, extraModules: [TEST_MODULE, NEWER_TEST_MODULE] };
    const older = await connect(olderLaunch);
    const user = await connect(newerLaunch, PATIENT_WAIT);

    const missingMethod = await rejectionOf(user.call(NEWER_METHOD, null));
    const pidAtConnect = user.service.pid;
    await stopService(launch.stateDir);
    const restarted = await connect(olderLaunch);
    const afterReconnect = await user.call(TEST_METHODS.echo, "still older");

    expect(missingMethod.code).toBe("outdated");
    expect(pidAtConnect).toBe(older.service.pid);
    expect(afterReconnect).toBe("still older");
    expect(user.service.pid).toBe(restarted.service.pid);
    expect(isProcessAlive(restarted.service.pid)).toBe(true);
  });

  test("a client older than the service is told so at a method the service no longer has, and never replaces it", async () => {
    const launch = await throwawayLaunch();
    const newer = await connect({ ...launch, protocolVersion: PROTOCOL_VERSION + 1 });
    const older = await connect({ ...launch, extraModules: [TEST_MODULE, NEWER_TEST_MODULE] });

    const removedMethod = await rejectionOf(older.call(NEWER_METHOD, null));

    expect(removedMethod.code).toBe("client_outdated");
    expect(older.service.pid).toBe(newer.service.pid);
    expect(isProcessAlive(newer.service.pid)).toBe(true);
  });

  test("an event subscription on a connection the service closed reaches the service running now", async () => {
    const launch = await throwawayLaunch();
    const starter = await connect(launch);
    const user = await connect(launch, PATIENT_WAIT);
    const beforeStop = iterate(user, { all: true });
    await append(starter, sessionUpdated(sessionA));
    const [seen] = await take(beforeStop, 1);
    await stopService(launch.stateDir);
    const restarted = await connect(launch);

    const fromNow = iterate(user, { all: true });
    const fromCursor = iterate(user, { all: true }, seen!.cursor);
    // Answered after the service took the subscriptions, which this connection sent first
    await user.call(TEST_METHODS.echo, "subscribed");
    await append(restarted, sessionDeleted(sessionA));

    const deleted = { type: "session.deleted", session: sessionA };
    expect(await take(fromNow, 1)).toMatchObject([deleted]);
    expect(await take(fromCursor, 1)).toMatchObject([deleted]);
  });

  test("a frame that is no JSON closes only its connection", async () => {
    const connection = await connect(sharedLaunch);
    const badClient = createConnection(servicePaths(sharedLaunch.stateDir).socket);
    const badClientClosed = new Promise((resolve) => badClient.once("close", resolve));

    badClient.write("not json\n");
    await badClientClosed;

    expect(await connection.call(TEST_METHODS.echo, "still serving")).toBe("still serving");
  });

  test("the socket is private to the user and the service keeps the inherited umask", async () => {
    const connection = await connect(sharedLaunch);

    expect(await connection.call(TEST_METHODS.umask, null)).toBe(process.umask());
    expect(statSync(servicePaths(sharedLaunch.stateDir).socket).mode & 0o777).toBe(0o600);
    expect(statSync(sharedLaunch.stateDir).mode & 0o777).toBe(0o700);
  });

  test("the socket path stays below 108 bytes for a 200-character state dir", async () => {
    const longStateDir = join(root, "long-").padEnd(LONG_STATE_DIR_LENGTH, "x");
    const launch = await throwawayLaunch(longStateDir);

    const connection = await connect(launch);

    expect(longStateDir.length).toBe(LONG_STATE_DIR_LENGTH);
    expect(Buffer.byteLength(servicePaths(longStateDir).socket)).toBeLessThan(SOCKET_PATH_LIMIT_BYTES);
    expect(connection.service.pid).toBeGreaterThan(0);
  });
});
