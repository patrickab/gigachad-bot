// Conformance suite of `pendingMessages` and `pending.updated`. Each listing is awaited as its event before it is read,
// so the read cannot race the harness's own record of the message.
import { describe, expect, test } from "bun:test";
import type { EngineEvent, PendingMessage, SessionId } from "harness-bridge";

import {
  createSubjectSession,
  isAssistantItemAdded,
  readEvents,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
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

    async function newSession(): Promise<SessionId> {
      return (await createSubjectSession(engine(), subject)).id;
    }

    function send(session: SessionId, text: string, delivery?: "steer" | "queue") {
      return engine().send(session, { message: [{ type: "text", text }], ...(delivery ? { delivery } : {}) });
    }

    test("an idle session has no pending messages", async () => {
      const capabilities = harnessCapabilities();
      if (!capabilities.has("steer") && !capabilities.has("queue")) return;
      expect(await engine().pendingMessages(await newSession())).toEqual([]);
    });

    test(
      "a message queued while a turn runs is listed until its turn starts, and a resume replays the changes",
      async () => {
        if (!isQueueTested()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const runningTurn = await send(session, subject.scenarios.slowReply());
          const queuedTurn = await send(session, QUEUED_TEXT, "queue");

          const listed = await events.until(isPendingList([pendingOf("queue", QUEUED_TEXT)]));
          expect(await engine().pendingMessages(session)).toEqual(listed.pending);

          const drained = await events.until(isPendingList([]));
          expect((await engine().awaitTurn(runningTurn)).status).toBe("completed");
          expect((await engine().awaitTurn(queuedTurn)).status).toBe("completed");
          expect(await engine().pendingMessages(session)).toEqual([]);

          const original = events.seen.filter(isPendingEvent);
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
          await engine().awaitTurn(queuedTurn);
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
