// Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition } from "harness-bridge";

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
  });
}
