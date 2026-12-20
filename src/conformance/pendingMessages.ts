// Conformance suite: `pendingMessages` and the `pending.updated` events of a harness declaring `steer` or `queue`.
// - Follow-ups (`queue`) are covered for every subject: a message queued behind a slow reply or a busy turn
// - Steers only where the subject has the `holdSteer` scenario: a steer is read at once by a harness that cannot be
//   made to hold it, so its pending state would be too short to observe. The steer is sent once the scenario's first
//   assistant message shows: before the harness's turn starts the engine may park it as a queued turn instead
// - Each listing is awaited as its `pending.updated` before `pendingMessages` is read, so the read never races the
//   harness's own record of the message
// Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, PendingMessage, SessionId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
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
      const created = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      return created.id;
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

/** A pending message as the tests name it: its id and time are the harness's. */
type ExpectedPending = Pick<PendingMessage, "delivery" | "text">;

function pendingOf(delivery: PendingMessage["delivery"], text: string): ExpectedPending {
  return { delivery, text };
}

function isAssistantItemAdded(event: EngineEvent): boolean {
  return event.type === "item.added" && event.item.type === "assistant";
}

function isPendingEvent(event: EngineEvent): event is PendingEvent {
  return event.type === "pending.updated";
}

/** Matches a `pending.updated` whose list holds exactly `expected`, in order. */
function isPendingList(expected: ExpectedPending[]): (event: EngineEvent) => event is PendingEvent {
  return (event): event is PendingEvent => {
    if (!isPendingEvent(event) || event.pending.length !== expected.length) return false;
    return event.pending.every(
      (message, index) => message.delivery === expected[index]!.delivery && message.text === expected[index]!.text,
    );
  };
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
type EventReader = {
  seen: EngineEvent[];
  until<Wanted extends EngineEvent>(isWanted: (event: EngineEvent) => event is Wanted): Promise<Wanted>;
  until(isWanted: (event: EngineEvent) => boolean): Promise<EngineEvent>;
  close(): Promise<void>;
};

function readEvents(stream: AsyncIterable<EngineEvent>): EventReader {
  const iterator = stream[Symbol.asyncIterator]();
  const seen: EngineEvent[] = [];
  return {
    seen,
    async until(isWanted: (event: EngineEvent) => boolean) {
      const earlier = seen.find(isWanted);
      if (earlier !== undefined) return earlier;
      while (true) {
        const step = await iterator.next();
        if (step.done) throw new Error("The session's events ended before the awaited event");
        seen.push(step.value);
        if (isWanted(step.value)) return step.value;
      }
    },
    async close() {
      await iterator.return?.();
    },
  };
}
