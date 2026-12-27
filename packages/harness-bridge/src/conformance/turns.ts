// Conformance suite: one turn runs end to end on a fresh session, with its summary and usage figures.
import { describe, expect, test } from "bun:test";
import type { SessionId, TurnResult, TurnUsage } from "harness-bridge";

import {
  createSubjectSession,
  endedResultOf,
  isAssistantItemAdded,
  readEvents,
  rejectionOf,
  textMessage,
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
          const usage = (awaitedResult as Extract<TurnResult, { status: "completed" }>).usage;
          if (!subject.reportsTurnUsage) {
            expect(usage).toBeNull();
            return;
          }
          expectSaneUsage(usage);
        } finally {
          await events.return?.();
        }
      },
      TURN_TIMEOUT_MS,
    );

    async function newSession(): Promise<SessionId> {
      return (await createSubjectSession(engine(), subject)).id;
    }

    async function endedTurn(session: SessionId, text: string): Promise<TurnResult> {
      return engine().awaitTurn(await engine().send(session, { message: textMessage(text) }));
    }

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
        expect(await engine().sessionUsage(session)).toEqual(summedUsage(results));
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
          expect(usageWhileRunning).toEqual(summedUsage([endedResult]));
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

/** The usage of the completed `results` added up; `costUsd` is null when none reported a cost. */
function summedUsage(results: TurnResult[]): TurnUsage {
  const usages = results.flatMap((result) => (result.status === "completed" && result.usage !== null ? [result.usage] : []));
  const sumOf = (count: (usage: TurnUsage) => number) => usages.reduce((sum, usage) => sum + count(usage), 0);
  const hasCost = usages.some((usage) => usage.costUsd !== null);
  return {
    inputTokens: sumOf((usage) => usage.inputTokens),
    outputTokens: sumOf((usage) => usage.outputTokens),
    cacheReadTokens: sumOf((usage) => usage.cacheReadTokens),
    cacheWriteTokens: sumOf((usage) => usage.cacheWriteTokens),
    costUsd: hasCost ? sumOf((usage) => usage.costUsd ?? 0) : null,
  };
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
