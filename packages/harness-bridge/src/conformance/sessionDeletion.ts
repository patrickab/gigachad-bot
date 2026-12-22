// Conformance suite: `deleteSession` on a session with a running turn, a written workspace file and (with `fork`) a
// fork. One deletion runs before the tests, which then check its effects: the running turn ends interrupted before
// `session.deleted`, the `{ session }` iteration ends after it, scope `{ all: true }` carries it and replays it exactly
// from a cursor, the id and an unknown id fail `not_found`, the workspace and the fork stay. Runs only when the
// subject's harness declares `delete`; the capability suite covers the other side. Uses the `Engine` contract only.
import { beforeAll, describe, expect, test } from "bun:test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type EngineEvent,
  type SessionId,
  type SessionSummary,
  type TurnId,
  type TurnResult,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;
const WRITTEN_FILE = "kept.txt";
const WRITTEN_CONTENT = "kept\n";

/** What the deletion before the tests left to check. */
type Deletion = {
  session: SessionSummary;
  busyTurn: TurnId;
  busyTurnResult: TurnResult;
  /** The `{ session }` events from the busy turn's start until the iteration ended. */
  sessionEvents: EngineEvent[];
  /** The `{ all: true }` events from before the busy turn until this session's `session.deleted`. */
  allEvents: EngineEvent[];
  fork: SessionSummary | undefined;
};

export function registerSessionDeletionSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: session deletion`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isDeleteDeclared = () => harnessCapabilities().has("delete");
    let deletion: Deletion;

    beforeAll(async () => {
      if (!isDeleteDeclared()) return;
      deletion = await deleteRunningSession(engine(), subject, harnessCapabilities().has("fork"));
    }, TURN_TIMEOUT_MS);

    test("the running turn ends interrupted before the session is deleted", () => {
      if (!isDeleteDeclared()) return;
      const { busyTurn, busyTurnResult, sessionEvents } = deletion;
      expect(busyTurnResult).toEqual({ status: "interrupted" });
      const turnEnded = sessionEvents.findIndex((event) => event.type === "turn.ended" && event.turn === busyTurn);
      const deleted = sessionEvents.findIndex((event) => event.type === "session.deleted");
      expect(turnEnded).toBeGreaterThanOrEqual(0);
      expect(deleted).toBeGreaterThan(turnEnded);
    });

    test("the { session } iteration ends with session.deleted", () => {
      if (!isDeleteDeclared()) return;
      const { session, sessionEvents } = deletion;
      expect(sessionEvents.at(-1)).toMatchObject({ type: "session.deleted", session: session.id });
    });

    test("the { all: true } iteration carries session.deleted and replays it exactly from an earlier cursor", async () => {
      if (!isDeleteDeclared()) return;
      const { session, allEvents } = deletion;
      const deleted = allEvents.at(-1);
      expect(deleted).toMatchObject({ type: "session.deleted", session: session.id });
      const earlier = allEvents.at(-2);
      if (earlier === undefined) throw new Error("No { all: true } event arrived before session.deleted to resume from");

      const resumed = engine().events({ all: true }, earlier.cursor)[Symbol.asyncIterator]();
      try {
        const replayed = await eventsUntil(resumed, (event) => isDeletionOf(event, session.id));
        expect(replayed.at(-1)).toEqual(deleted!);
      } finally {
        await resumed.return?.();
      }
    }, TURN_TIMEOUT_MS);

    test("every operation on the deleted id and on an unknown id fails not_found", async () => {
      if (!isDeleteDeclared()) return;
      const { session } = deletion;
      for (const id of [session.id, UNKNOWN_SESSION]) {
        await expectNotFound(engine().getSession(id));
        await expectNotFound(engine().transcript(id));
        await expectNotFound(engine().send(id, { message: [{ type: "text", text: subject.scenarios.reply("x") }] }));
        await expectNotFound(engine().interrupt(id));
        await expectNotFound(engine().deleteSession(id));
        await expectNotFound(engine().events({ session: id })[Symbol.asyncIterator]().next());
      }
      const { items } = await engine().list({ workspace: session.workspace });
      expect(items.map((listed) => listed.id)).not.toContain(session.id);
    }, TURN_TIMEOUT_MS);

    test("the workspace is left as it is", async () => {
      if (!isDeleteDeclared()) return;
      expect(await readFile(join(deletion.session.workspace, WRITTEN_FILE), "utf8")).toBe(WRITTEN_CONTENT);
    });

    test("a fork of the deleted session keeps existing", async () => {
      if (!isDeleteDeclared() || deletion.fork === undefined) return;
      const { fork } = deletion;
      expect((await engine().getSession(fork.id)).id).toBe(fork.id);
      expect((await engine().transcript(fork.id)).items.length).toBeGreaterThan(0);
    });
  });
}

/** Writes a file, forks (when `isForkDeclared`), starts a busy turn and deletes the session while it runs. */
async function deleteRunningSession(engine: Engine, subject: ConformanceSubject, isForkDeclared: boolean): Promise<Deletion> {
  const session = await engine.createSession({
    agent: EMPTY_AGENT,
    harness: subject.harness,
    model: subject.model,
    workspace: await subject.workspace(),
  });
  const writeTurn = await engine.send(session.id, {
    message: [{ type: "text", text: subject.scenarios.writeFile(WRITTEN_FILE, WRITTEN_CONTENT) }],
  });
  expect(await engine.awaitTurn(writeTurn)).toMatchObject({ status: "completed" });
  const fork = isForkDeclared ? await engine.fork(session.id) : undefined;

  const allScope = engine.events({ all: true })[Symbol.asyncIterator]();
  const sessionScope = engine.events({ session: session.id })[Symbol.asyncIterator]();
  try {
    const busyTurn = await engine.send(session.id, { message: [{ type: "text", text: subject.scenarios.busy() }] });
    const beforeDeletion = await eventsUntil(sessionScope, (event) => event.type === "turn.started" && event.turn === busyTurn);
    // Gives the all scope an event of this session before the deletion, a cursor to resume from.
    const allBeforeDeletion = await eventsUntil(allScope, (event) => isRunningUpdateOf(event, session.id));
    const busyTurnResult = engine.awaitTurn(busyTurn);
    await engine.deleteSession(session.id);
    return {
      session,
      busyTurn,
      busyTurnResult: await busyTurnResult,
      sessionEvents: [...beforeDeletion, ...(await eventsUntilDone(sessionScope))],
      allEvents: [...allBeforeDeletion, ...(await eventsUntil(allScope, (event) => isDeletionOf(event, session.id)))],
      fork,
    };
  } finally {
    await sessionScope.return?.();
    await allScope.return?.();
  }
}

function isRunningUpdateOf(event: EngineEvent, session: SessionId): boolean {
  return event.type === "session.updated" && event.session === session && event.summary.status === "running";
}

function isDeletionOf(event: EngineEvent, session: SessionId): boolean {
  return event.type === "session.deleted" && event.session === session;
}

/** The events up to and including the first one matching `isLast`. */
async function eventsUntil(
  events: AsyncIterator<EngineEvent>,
  isLast: (event: EngineEvent) => boolean,
): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error("The events ended before the awaited event arrived");
    collected.push(step.value);
    if (isLast(step.value)) return collected;
  }
}

async function eventsUntilDone(events: AsyncIterator<EngineEvent>): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  for (let step = await events.next(); !step.done; step = await events.next()) collected.push(step.value);
  return collected;
}

async function expectNotFound(operation: Promise<unknown>): Promise<void> {
  const error = await operation.then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(EngineError);
  expect((error as EngineError).code).toBe("not_found");
}
