// Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says.
// A completed turn's `usage` is the same in `awaitTurn` and `turn.ended`: token counts where the subject's harness
// reports them (`subject.reportsTurnUsage`), `null` otherwise. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, TurnId, TurnResult, TurnUsage } from "harness-bridge";

import { useEngine, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

export function registerTurnSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: turns`, () => {
    const engine = useEngine(subject);

    test(
      "a text message on a new session completes, and the session is idle afterwards",
      async () => {
        const workspace = await subject.workspace();
        const created = await engine().createSession({
          agent: EMPTY_AGENT,
          harness: subject.harness,
          model: subject.model,
          workspace,
        });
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
        const session = await engine().createSession({
          agent: EMPTY_AGENT,
          harness: subject.harness,
          model: subject.model,
          workspace: await subject.workspace(),
        });
        const events = engine().events({ session: session.id })[Symbol.asyncIterator]();
        try {
          const turn = await engine().send(session.id, { message: [{ type: "text", text: "Say hello." }] });
          const endedResult = await turnEndedResult(events, turn);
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
  });
}

/** The result `turn.ended` carries for `turn`. */
async function turnEndedResult(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TurnResult> {
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before turn ${turn} did`);
    const event = step.value;
    if (event.type === "turn.ended" && event.turn === turn) return event.result;
  }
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
