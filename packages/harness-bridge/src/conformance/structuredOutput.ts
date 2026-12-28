// Conformance suite: a turn sent with an output schema ends with the typed value or fails `output_invalid` /
// `output_missing`, in `awaitTurn` and `turn.ended` alike.
import { describe, expect, test } from "bun:test";
import type { JsonSchema, SessionId, TurnResult } from "harness-bridge";

import {
  createSubjectSession,
  endedResultOf,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const VERDICT_SCHEMA: JsonSchema = {
  type: "object",
  properties: { verdict: { type: "string" }, score: { type: "number" } },
  required: ["verdict", "score"],
  additionalProperties: false,
};
const VERDICT = { verdict: "accepted", score: 3 };

export function registerStructuredOutputSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: structured output`, () => {
    const engine = useEngine(subject);

    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isStructuredOutputDeclared = () => harnessCapabilities().has("structuredOutput");

    const createSession = async (): Promise<SessionId> => (await createSubjectSession(engine(), subject)).id;

    const resultOfReply = async (replyText: string, outputSchema?: JsonSchema): Promise<TurnResult> => {
      const session = await createSession();
      const events = engine().events({ session })[Symbol.asyncIterator]();
      try {
        const message = [{ type: "text" as const, text: subject.scenarios.reply(replyText) }];
        const turn = await engine().send(session, { message, ...(outputSchema === undefined ? {} : { outputSchema }) });
        const result = await engine().awaitTurn(turn);
        expect(await endedResultOf(events, turn)).toEqual(result);
        return result;
      } finally {
        await events.return?.();
      }
    };

    test("a JSON reply matching the schema completes with that value as output", async () => {
      if (!isStructuredOutputDeclared()) return;
      const result = await resultOfReply(JSON.stringify(VERDICT), VERDICT_SCHEMA);
      expect(result).toMatchObject({ status: "completed", output: VERDICT });
    }, TURN_TIMEOUT_MS);

    test("a reply that is not JSON, or JSON not matching the schema, fails output_invalid", async () => {
      if (!isStructuredOutputDeclared()) return;
      for (const replyText of ["not json at all", JSON.stringify({ verdict: 3 })]) {
        const result = await resultOfReply(replyText, VERDICT_SCHEMA);
        expect(result).toMatchObject({ status: "failed", reason: "output_invalid" });
      }
    }, TURN_TIMEOUT_MS);

    test("an empty reply fails output_missing", async () => {
      if (!isStructuredOutputDeclared()) return;
      const result = await resultOfReply("", VERDICT_SCHEMA);
      expect(result).toMatchObject({ status: "failed", reason: "output_missing" });
    }, TURN_TIMEOUT_MS);

    test("a turn sent without a schema has no output", async () => {
      if (!isStructuredOutputDeclared()) return;
      const result = await resultOfReply(JSON.stringify(VERDICT));
      expect(result.status).toBe("completed");
      expect("output" in result).toBe(false);
    }, TURN_TIMEOUT_MS);
  });
}
