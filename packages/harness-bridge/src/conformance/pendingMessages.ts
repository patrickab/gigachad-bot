// Conformance suite of `pendingMessages` and `pending.updated`. Each listing is awaited as its event before it is read,
// so the read cannot race the harness's own record of the message.
import { describe, expect, test } from "bun:test";
import type { EngineEvent, PendingMessage, SessionId, TurnId } from "harness-bridge";

import {
  completeTurn,
  isAssistantItemAdded,
  isEndOf,
  newSubjectSession,
  readEvents,
  transcriptOf,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
  type EventReader,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const QUEUED_TEXT = "queued-pending-marker";
const STEER_TEXT = "steer-pending-marker";

type PendingEvent = Extract<EngineEvent, { type: "pending.updated" }>;

export function registerPendingMessageSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: pending messages`, () => {
    const engine = useEngine(subject);
    const resumingEngine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    const isQueueTested = () => harnessCapabilities().has("queue");
    const isSteerTested = () => harnessCapabilities().has("steer") && subject.scenarios.holdSteer !== undefined;

    const newSession = () => newSubjectSession(engine(), subject);

    function send(session: SessionId, text: string, delivery?: "steer" | "queue") {
      return engine().send(session, { message: [{ type: "text", text }], ...(delivery ? { delivery } : {}) });
    }

    /** Only the next message sent after the interrupt starts a turn, and the conversation never holds `droppedText`. */
    async function expectDropped(session: SessionId, events: EventReader, interruptedTurn: TurnId, droppedText: string) {
      const laterTurn = await completeTurn(engine(), session, "hello");
      await events.until(isEndOf(laterTurn));
      const startedTurns = events.seen.flatMap((event) => (event.type === "turn.started" ? [event.turn] : []));
      expect(startedTurns).toEqual([interruptedTurn, laterTurn]);
      expect(JSON.stringify(await transcriptOf(engine(), session))).not.toContain(droppedText);
    }

    test("an idle session has no pending messages", async () => {
      const capabilities = harnessCapabilities();
      if (!capabilities.has("steer") && !capabilities.has("queue")) return;
      expect(await engine().pendingMessages(await newSession())).toEqual([]);
    });

    test(
      "a message queued while a turn runs is listed until it runs as the next turn, and a resume replays the changes",
      async () => {
        if (!isQueueTested()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const runningTurn = await send(session, subject.scenarios.slowReply());
          const queuedTurn = await send(session, QUEUED_TEXT, "queue");
          expect(queuedTurn).not.toBe(runningTurn);

          const listed = await events.until(isPendingList([pendingOf("queue", QUEUED_TEXT)]));
          expect(await engine().pendingMessages(session)).toEqual(listed.pending);

          const drained = await events.until(isPendingList([]));
          expect((await engine().awaitTurn(runningTurn)).status).toBe("completed");
          expect((await engine().awaitTurn(queuedTurn)).status).toBe("completed");
          expect(await engine().pendingMessages(session)).toEqual([]);
          expect((await engine().getSession(session)).status).toBe("idle");

          await events.until(isEndOf(queuedTurn));
          const turnEvents = events.seen.flatMap((event) =>
            event.type === "turn.started" || event.type === "turn.ended" ? [[event.type, event.turn]] : [],
          );
          expect(turnEvents).toEqual([
            ["turn.started", runningTurn],
            ["turn.ended", runningTurn],
            ["turn.started", queuedTurn],
            ["turn.ended", queuedTurn],
          ]);

          const original = events.seen.filter(isPendingEvent);
          expect(original.map((event) => event.pending.length)).toEqual([1, 0]);
          const before = events.seen[events.seen.indexOf(listed) - 1];
          if (before === undefined) throw new Error("No event came before the listing to resume from");
          const resumed = readEvents(resumingEngine().events({ session }, before.cursor));
          try {
            await resumed.until((event) => event.cursor === drained.cursor);
            expect(resumed.seen.filter(isPendingEvent)).toEqual(original);
          } finally {
            await resumed.close();
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "an interrupt drops a queued message and announces the empty list",
      async () => {
        if (!isQueueTested()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const busyTurn = await send(session, subject.scenarios.busy());
          const queuedTurn = await send(session, QUEUED_TEXT, "queue");
          await events.until(isPendingList([pendingOf("queue", QUEUED_TEXT)]));

          await engine().interrupt(session);
          await events.until(isPendingList([]));
          expect(await engine().pendingMessages(session)).toEqual([]);
          expect(await engine().awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
          expect(await engine().awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
          await expectDropped(session, events, busyTurn, QUEUED_TEXT);
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    // A steer is sent once the first assistant message shows: before that the engine may park it as a queued turn.
    test(
      "an unread steer is listed with delivery steer until the harness reads it",
      async () => {
        if (!isSteerTested()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const turn = await send(session, subject.scenarios.holdSteer!());
          await events.until(isAssistantItemAdded);
          await send(session, STEER_TEXT, "steer");

          const listed = await events.until(isPendingList([pendingOf("steer", STEER_TEXT)]));
          expect(await engine().pendingMessages(session)).toEqual(listed.pending);

          await events.until(isPendingList([]));
          expect((await engine().awaitTurn(turn)).status).toBe("completed");
          expect(await engine().pendingMessages(session)).toEqual([]);
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "an interrupt drops an unread steer and announces the empty list",
      async () => {
        if (!isSteerTested()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const turn = await send(session, subject.scenarios.holdSteer!());
          await events.until(isAssistantItemAdded);
          await send(session, STEER_TEXT, "steer");
          await events.until(isPendingList([pendingOf("steer", STEER_TEXT)]));

          await engine().interrupt(session);
          await events.until(isPendingList([]));
          expect(await engine().pendingMessages(session)).toEqual([]);
          expect(await engine().awaitTurn(turn)).toEqual({ status: "interrupted" });
          await expectDropped(session, events, turn, STEER_TEXT);
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

type ExpectedPending = Pick<PendingMessage, "delivery" | "text">;

function pendingOf(delivery: PendingMessage["delivery"], text: string): ExpectedPending {
  return { delivery, text };
}

function isPendingEvent(event: EngineEvent): event is PendingEvent {
  return event.type === "pending.updated";
}

function isPendingList(expected: ExpectedPending[]): (event: EngineEvent) => event is PendingEvent {
  return (event): event is PendingEvent => {
    if (!isPendingEvent(event) || event.pending.length !== expected.length) return false;
    return event.pending.every(
      (message, index) => message.delivery === expected[index]!.delivery && message.text === expected[index]!.text,
    );
  };
}
