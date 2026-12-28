// Conformance suite: one turn runs end to end on a fresh session, with its summary and usage figures.
import { describe, expect, test } from "bun:test";
import type { SessionId, TurnResult, TurnUsage } from "harness-bridge";

import {
  createSubjectSession,
  endedResultOf,
  isAssistantItemAdded,
  newSubjectSession,
  readEvents,
  rejectionOf,
  summedUsage,
  textMessage,
  turnResultOf,
  useEngine,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const UNKNOWN_SESSION = "no-such-session" as SessionId;

export function registerTurnSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: turns`, () => {
    const engine = useEngine(subject);

    test(
      "a text message on a new session completes, and the session is idle afterwards",
      async () => {
        const workspace = await subject.workspace();
        const created = await createSubjectSession(engine(), subject, { workspace });
        expect(created).toMatchObject({ harness: subject.harness, model: subject.model, workspace });

        const turn = await engine().send(created.id, { message: [{ type: "text", text: "Say hello." }] });
        const result = await engine().awaitTurn(turn);
        expect(result.status).toBe("completed");

        const summary = await engine().getSession(created.id);
        expect(summary).toMatchObject({
          id: created.id,
          harness: subject.harness,
          model: subject.model,
          workspace,
          status: "idle",
          archived: false,
          pinned: false,
        });
        expect(summary.title.length).toBeGreaterThan(0);
        expect(summary.parent).toBeUndefined();
        for (const timestamp of [summary.createdAt, summary.updatedAt]) {
          expect(new Date(timestamp).toISOString()).toBe(timestamp);
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a completed turn carries the same usage in awaitTurn and turn.ended, token counts where the harness reports them",
      async () => {
        const session = await createSubjectSession(engine(), subject);
        const events = engine().events({ session: session.id })[Symbol.asyncIterator]();
        try {
          const turn = await engine().send(session.id, { message: [{ type: "text", text: "Say hello." }] });
          const endedResult = await endedResultOf(events, turn);
          const awaitedResult = await engine().awaitTurn(turn);

          expect(awaitedResult.status).toBe("completed");
          expect(endedResult).toEqual(awaitedResult);
          if (subject.reportsTurnUsage) expectSaneUsage(usageOf(awaitedResult));
        } finally {
          await events.return?.();
        }
      },
      TURN_TIMEOUT_MS,
    );

    const newSession = () => newSubjectSession(engine(), subject);
    const endedTurn = (session: SessionId, text: string) => turnResultOf(engine(), session, text);

    test(
      "sessionUsage adds up the usages awaitTurn answers, a failed and an interrupted turn counting nothing",
      async () => {
        const { reply, fail, busy } = subject.scenarios;
        const session = await newSession();
        expect(await engine().sessionUsage(session)).toEqual(summedUsage([]));

        const results = [await endedTurn(session, reply("one")), await endedTurn(session, fail())];
        const busyTurn = await engine().send(session, { message: textMessage(busy()) });
        await engine().interrupt(session);
        results.push(await engine().awaitTurn(busyTurn), await endedTurn(session, reply("two")));

        expect(results.map((result) => result.status)).toEqual(["completed", "failed", "interrupted", "completed"]);
        expect(await engine().sessionUsage(session)).toEqual(summedUsage(results.map(usageOf)));
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "sessionUsage leaves the running turn out",
      async () => {
        const { reply, slowReply } = subject.scenarios;
        const session = await newSession();
        const endedResult = await endedTurn(session, reply("one"));
        const events = readEvents(engine().events({ session }));
        try {
          const runningTurn = await engine().send(session, { message: textMessage(slowReply()) });
          await events.until(isAssistantItemAdded);
          const usageWhileRunning = await engine().sessionUsage(session);
          const { status } = await engine().getSession(session);
          await engine().interrupt(session);
          await engine().awaitTurn(runningTurn);

          expect(status).toBe("running");
          expect(usageWhileRunning).toEqual(summedUsage([usageOf(endedResult)]));
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test("sessionUsage of an unknown session rejects not_found", async () => {
      expect((await rejectionOf(engine().sessionUsage(UNKNOWN_SESSION))).code).toBe("not_found");
    });
  });
}

/** The usage of a completed turn, null for any other. */
function usageOf(result: TurnResult): TurnUsage | null {
  return result.status === "completed" ? result.usage : null;
}

function expectSaneUsage(usage: TurnUsage | null): void {
  expect(usage).not.toBeNull();
  const { inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens } = usage as TurnUsage;
  for (const count of [inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens]) {
    expect(Number.isInteger(count)).toBe(true);
    expect(count).toBeGreaterThanOrEqual(0);
  }
  expect(inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens).toBeGreaterThan(0);
}
