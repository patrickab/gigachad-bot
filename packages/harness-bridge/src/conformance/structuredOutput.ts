// Conformance suite: a turn sent with an output schema ends with the typed value, or fails `output_invalid` /
// `output_missing`; a turn sent without one has no `output`. Every result is checked on `awaitTurn` and on the
// turn's `turn.ended` event alike. Runs only when the subject's harness declares `structuredOutput`. Each turn's reply is shaped by the subject's `reply` scenario. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, JsonSchema, SessionId, TurnId, TurnResult } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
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

    const createSession = async (): Promise<SessionId> => {
      const session = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      return session.id;
    };

    /** The result of a turn whose reply is `replyText`, sent with `outputSchema` when given; its event agrees. */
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

/** The result the `turn.ended` event of `turn` carries. */
async function endedResultOf(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TurnResult> {
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before turn ${turn} did`);
    const event = step.value;
    if (event.type === "turn.ended" && event.turn === turn) return event.result;
  }
}
