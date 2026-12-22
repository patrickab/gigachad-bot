// Conformance suite: live, resumable `events` for both scopes. Turn events and status changes of a turn arrive live,
// a cursor resumes exactly the later events on another connection, scope `{ all: true }` carries `session.updated`
// only, a cursor resumes only its own scope kind, and leaving the loop or closing the engine ends an iteration.
// Item events carry whole items: replacing by id over them ends with exactly the transcript's items of the turns.
// Never counts item updates: an engine may merge streamed updates of one item.
import { describe, expect, test } from "bun:test";
import {
  EngineError,
  type AgentDefinition,
  type Cursor,
  type Engine,
  type EngineEvent,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";

import { useEngine, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;

type SessionUpdated = Extract<EngineEvent, { type: "session.updated" }>;
type ItemEvent = Extract<EngineEvent, { type: "item.added" | "item.updated" }>;

/** Takes events until `isLast` holds for the events so far, then leaves the loop. */
async function collectUntil(
  stream: AsyncIterable<EngineEvent>,
  isLast: (events: EngineEvent[]) => boolean,
): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  for await (const event of stream) {
    collected.push(event);
    if (isLast(collected)) break;
  }
  return collected;
}

/** The turn has ended and the session went back to idle after running. */
function hasTurnSettled(events: EngineEvent[], turn: () => TurnId | undefined): boolean {
  const ended = events.findIndex((event) => event.type === "turn.ended" && event.turn === turn());
  const statuses = events.filter(isSessionUpdated).map((event) => event.summary.status);
  const wentIdleAfterRunning = statuses.lastIndexOf("idle") > statuses.indexOf("running") && statuses.includes("running");
  return ended !== -1 && wentIdleAfterRunning;
}

function isSessionUpdated(event: EngineEvent): event is SessionUpdated {
  return event.type === "session.updated";
}

function isItemEvent(event: EngineEvent): event is ItemEvent {
  return event.type === "item.added" || event.type === "item.updated";
}

/** The items as a consumer holds them after replacing its copy by id with each item event, in first-seen order. */
function itemsReplacedById(events: EngineEvent[]): TranscriptItem[] {
  const itemsById = new Map<string, TranscriptItem>();
  for (const event of events.filter(isItemEvent)) itemsById.set(event.item.id, event.item);
  return [...itemsById.values()];
}

async function rejectionOf(operation: Promise<unknown>): Promise<EngineError> {
  const error = await operation.then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(EngineError);
  return error as EngineError;
}

/** The first event of `stream`, or its rejection. */
async function firstOf(stream: AsyncIterable<EngineEvent>): Promise<EngineEvent | undefined> {
  const iterator = stream[Symbol.asyncIterator]();
  const first = await iterator.next();
  await iterator.return?.();
  return first.done ? undefined : first.value;
}

export function registerEventSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: events`, () => {
    const engine = useEngine(subject);

    async function newSession(target: Engine = engine()): Promise<SessionSummary> {
      const workspace = await subject.workspace();
      return target.createSession({ agent: EMPTY_AGENT, harness: subject.harness, model: subject.model, workspace });
    }

    function message(text: string) {
      return { message: [{ type: "text" as const, text }] };
    }

    /** Runs one slow turn on `session` while its events stream; answers them up to the turn's settling. */
    async function streamOneTurn(session: SessionId) {
      let turn: TurnId | undefined;
      const stream = engine().events({ session });
      const collecting = collectUntil(stream, (events) => hasTurnSettled(events, () => turn));
      turn = await engine().send(session, message(subject.scenarios.slowReply()));
      const result = await engine().awaitTurn(turn);
      return { turn, result, events: await collecting };
    }

    test(
      "a session stream yields the turn's start, status changes and end live, and nothing from before the call",
      async () => {
        const session = await newSession();
        const earlierTurn = await engine().send(session.id, message("hello"));
        await engine().awaitTurn(earlierTurn);

        const { turn, result, events } = await streamOneTurn(session.id);

        const turnIds = events.flatMap((event) => ("turn" in event ? [event.turn] : []));
        expect(turnIds).not.toContain(earlierTurn);
        expect(events.every((event) => event.session === session.id)).toBe(true);
        expect(new Set(events.map((event) => event.cursor)).size).toBe(events.length);

        const started = events.findIndex((event) => event.type === "turn.started");
        const ended = events.findIndex((event) => event.type === "turn.ended");
        expect(events[started]).toMatchObject({ type: "turn.started", turn });
        expect(events[ended]).toEqual(expect.objectContaining({ type: "turn.ended", turn, result }));
        expect(started).toBeLessThan(ended);

        const summaries = events.filter(isSessionUpdated).map((event) => event.summary);
        expect(summaries[0]?.status).toBe("running");
        // A later change of `updatedAt` alone need not be announced: the last summary may be older there.
        const current = await engine().getSession(session.id);
        const lastSummary = summaries.at(-1) as SessionSummary;
        expect(lastSummary).toEqual({ ...current, updatedAt: lastSummary.updatedAt });
        expect(Date.parse(lastSummary.updatedAt)).toBeLessThanOrEqual(Date.parse(current.updatedAt));
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a session's first turn announces the harness's own session id in both scopes, as getSession answers it",
      async () => {
        const session = await newSession();
        const announcesId = (events: EngineEvent[]) =>
          events.some((event) => isSessionUpdated(event) && event.session === session.id && !!event.summary.harnessSessionId);
        const inSession = collectUntil(engine().events({ session: session.id }), announcesId);
        const inAll = collectUntil(engine().events({ all: true }), announcesId);

        await engine().awaitTurn(await engine().send(session.id, message("hello")));

        const { harnessSessionId } = await engine().getSession(session.id);
        expect(harnessSessionId).toMatch(/^[^/]+$/);
        for (const events of [await inSession, await inAll]) {
          const own = events.filter(isSessionUpdated).filter((event) => event.session === session.id);
          expect(own.at(-1)?.summary.harnessSessionId).toBe(harnessSessionId);
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "resuming from a mid-turn cursor on a new connection yields the later events in order, items possibly merged",
      async () => {
        const session = await newSession();
        const { events } = await streamOneTurn(session.id);
        const midTurnIndexes = [
          events.findIndex((event) => event.type === "turn.started"),
          events.findIndex((event) => event.type === "item.updated"),
          events.findIndex((event) => event.type === "turn.ended"),
        ];
        expect(midTurnIndexes).not.toContain(-1);
        const lastCursor = events.at(-1)?.cursor;

        const reconnected = await subject.connect();
        try {
          for (const index of midTurnIndexes) {
            const cursor = events[index]?.cursor as Cursor;
            const resumed = await collectUntil(reconnected.events({ session: session.id }, cursor), (later) =>
              later.some((event) => event.cursor === lastCursor),
            );
            const later = events.slice(index + 1);
            expect(resumed.filter((event) => !isItemEvent(event))).toEqual(later.filter((event) => !isItemEvent(event)));
            const laterItems = later.filter(isItemEvent).map((event) => event.item);
            for (const event of resumed.filter(isItemEvent)) expect(laterItems).toContainEqual(event.item);
            expect(itemsReplacedById(resumed)).toEqual(itemsReplacedById(later));
          }
        } finally {
          await reconnected.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "during a slow reply the assistant item arrives as item.added and grows through item.updated, whole each time",
      async () => {
        const session = await newSession();
        const { events } = await streamOneTurn(session.id);

        const assistantEvents = events.filter(isItemEvent).filter((event) => event.item.type === "assistant");
        const [added, ...updates] = assistantEvents;
        expect(added?.type).toBe("item.added");
        expect(updates.length).toBeGreaterThan(0);
        expect(updates.every((event) => event.type === "item.updated" && event.item.id === added?.item.id)).toBe(true);

        const texts = assistantEvents.map((event) => (event.item.type === "assistant" ? event.item.text : ""));
        const isEachTextAnExtension = texts.every((text, index) => index === 0 || text.startsWith(texts[index - 1] ?? ""));
        expect(isEachTextAnExtension).toBe(true);
        expect(new Set(texts).size).toBeGreaterThan(1);

        const { items } = await engine().transcript(session.id);
        expect(assistantEvents.at(-1)?.item).toEqual(items.find((item) => item.id === added?.item.id));
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "after turns with reasoning and a tool call, the items replaced by id equal the transcript's items of those turns",
      async () => {
        const session = await newSession();
        const turns: TurnId[] = [];
        const scenarioTexts = [subject.scenarios.reasoning(), subject.scenarios.toolCall()];
        const haveAllTurnsEnded = (events: EngineEvent[]) =>
          events.filter((event) => event.type === "turn.ended").length === scenarioTexts.length;
        const collecting = collectUntil(engine().events({ session: session.id }), haveAllTurnsEnded);
        for (const text of scenarioTexts) {
          const turn = await engine().send(session.id, message(text));
          await engine().awaitTurn(turn);
          turns.push(turn);
        }
        const events = await collecting;

        const isOfTheTurns = (item: TranscriptItem) => turns.includes(item.turn);
        const fromEvents = itemsReplacedById(events).filter(isOfTheTurns);
        const { items } = await engine().transcript(session.id);
        expect(fromEvents).toEqual(items.filter(isOfTheTurns));
        const kinds = fromEvents.map((item) => item.type);
        expect(kinds).toEqual(expect.arrayContaining(["user", "reasoning", "assistant", "tool_call", "tool_result"]));
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "the all scope yields session.updated for a session created after the call, and no other kind",
      async () => {
        let session: SessionSummary | undefined;
        const ownStatuses = (events: EngineEvent[]) =>
          events.flatMap((event) => (isSessionUpdated(event) && event.session === session?.id ? [event.summary.status] : []));
        const collecting = collectUntil(engine().events({ all: true }), (events) => {
          const statuses = ownStatuses(events);
          return statuses.includes("running") && statuses.lastIndexOf("idle") > statuses.indexOf("running");
        });
        session = await newSession();
        await engine().awaitTurn(await engine().send(session.id, message("hello")));

        const events = await collecting;
        expect(events.every(isSessionUpdated)).toBe(true);
        const first = events.find((event) => event.session === session?.id) as SessionUpdated;
        expect(first.summary).toMatchObject({ id: session.id, workspace: session.workspace });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a cursor of the other scope kind rejects invalid_input",
      async () => {
        const allStream = engine().events({ all: true });
        const session = await newSession();
        const allCursor = (await firstOf(allStream))?.cursor as Cursor;
        const sessionStream = engine().events({ session: session.id });
        await engine().awaitTurn(await engine().send(session.id, message("hello")));
        const sessionCursor = (await firstOf(sessionStream))?.cursor as Cursor;

        const sessionResumedAsAll = await rejectionOf(firstOf(engine().events({ all: true }, sessionCursor)));
        expect(sessionResumedAsAll.code).toBe("invalid_input");
        const allResumedAsSession = await rejectionOf(firstOf(engine().events({ session: session.id }, allCursor)));
        expect(allResumedAsSession.code).toBe("invalid_input");
      },
      TURN_TIMEOUT_MS,
    );

    test("an unknown session rejects not_found", async () => {
      const error = await rejectionOf(firstOf(engine().events({ session: UNKNOWN_SESSION })));
      expect(error.code).toBe("not_found");
    });

    test(
      "leaving the loop ends the iteration, and closing the engine ends an open one",
      async () => {
        const session = await newSession();
        const iterator = engine().events({ session: session.id })[Symbol.asyncIterator]();
        const turn = await engine().send(session.id, message("hello"));
        expect((await iterator.next()).done).toBe(false);
        await iterator.return?.();
        expect(await iterator.next()).toEqual({ done: true, value: undefined });
        expect((await engine().awaitTurn(turn)).status).toBe("completed");

        const closing = await subject.connect();
        const pending = closing.events({ session: session.id })[Symbol.asyncIterator]().next();
        await closing.close();
        expect(await pending).toEqual({ done: true, value: undefined });
      },
      TURN_TIMEOUT_MS,
    );
  });
}
