// Conformance suite: `handoff` gives a value of its schema, and `btw` answers with text or a typed value and its usage, and leaves the session as it was, idle or
// running. Each runs only when the subject's harness declares it. Each answer is shaped by the subject's `reply`
// scenario. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, JsonSchema, SessionId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TITLE_SCHEMA: JsonSchema = { type: "object", properties: { title: { type: "string" } }, required: ["title"] };
const textMessage = (text: string) => [{ type: "text" as const, text }];

export function registerBtwSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: btw`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isBtwDeclared = () => harnessCapabilities().has("btw");

    const sessionWithOneTurn = async (): Promise<SessionId> => {
      const { id } = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      await engine().awaitTurn(await engine().send(id, { message: textMessage(subject.scenarios.reply("done")) }));
      return id;
    };

    test("an answer comes back with its usage and leaves the session as it was", async () => {
      if (!isBtwDeclared()) return;
      const session = await sessionWithOneTurn();
      const before = [await engine().transcript(session), await engine().getSession(session)];

      const result = await engine().btw(session, { message: textMessage(subject.scenarios.reply("by the way")) });

      expect(result).toMatchObject({ status: "completed", text: "by the way" });
      expect(result.usage?.outputTokens).toBeGreaterThan(0);
      expect([await engine().transcript(session), await engine().getSession(session)]).toEqual(before);
    }, TURN_TIMEOUT_MS);

    test("a schema gives a typed output, a text that does not match it fails output_invalid", async () => {
      if (!isBtwDeclared()) return;
      const session = await sessionWithOneTurn();
      const askFor = (reply: string) =>
        engine().btw(session, { message: textMessage(subject.scenarios.reply(reply)), outputSchema: TITLE_SCHEMA });

      expect(await askFor('{"title":"Changelog"}')).toMatchObject({ status: "completed", output: { title: "Changelog" } });
      expect(await askFor("no JSON")).toMatchObject({ status: "failed", reason: "output_invalid" });
    }, TURN_TIMEOUT_MS);

    test("a handoff is a value of its schema and leaves the session as it was", async () => {
      if (!harnessCapabilities().has("handoff")) return;
      const session = await sessionWithOneTurn();
      const before = await engine().transcript(session);
      const handOff = (reply: string) =>
        engine().handoff(session, { schema: TITLE_SCHEMA, message: textMessage(subject.scenarios.reply(reply)) });

      expect(await handOff('{"title":"Changelog"}')).toMatchObject({ status: "completed", output: { title: "Changelog" } });
      expect(await handOff("no JSON")).toMatchObject({ status: "failed", reason: "output_invalid" });
      expect(await engine().transcript(session)).toEqual(before);
    }, TURN_TIMEOUT_MS);

    test("an unknown session rejects not_found and an empty message invalid_input", async () => {
      if (!isBtwDeclared()) return;
      const unknown = engine().btw("00000000-0000-0000-0000-000000000000" as SessionId, { message: textMessage("hello") });
      await expect(unknown).rejects.toMatchObject({ code: "not_found" });
      const empty = engine().btw(await sessionWithOneTurn(), { message: [] });
      await expect(empty).rejects.toMatchObject({ code: "invalid_input" });
    }, TURN_TIMEOUT_MS);
  });
}
