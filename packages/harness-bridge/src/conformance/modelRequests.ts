// Conformance suite: model requests (`modelRequests`) on a harness with the capability; `capabilities.ts` checks the
// refusal without it. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, ModelRequest, SessionId, TurnResult, TurnUsage } from "harness-bridge";

import {
  isAssistantItemAdded,
  readEvents,
  rejectionOf,
  textMessage,
  transcriptOf,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;
const TURN_TIMEOUT_MS = 60_000;

export function registerModelRequestSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: model requests`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isDeclared = () => harnessCapabilities().has("modelRequests");

    async function newSession(): Promise<SessionId> {
      const workspace = await subject.workspace();
      const { harness, model } = subject;
      return (await engine().createSession({ agent: EMPTY_AGENT, harness, model, workspace })).id;
    }

    async function endedTurn(session: SessionId, text: string): Promise<TurnResult> {
      return engine().awaitTurn(await engine().send(session, { message: textMessage(text) }));
    }

    test("an unknown session rejects not_found", async () => {
      if (!isDeclared()) return;
      expect(await rejectionOf(engine().modelRequests(UNKNOWN_SESSION))).toMatchObject({ code: "not_found" });
    });

    test(
      "a completed turn's requests name its tool calls and sum to its usage, each announced once",
      async () => {
        if (!isDeclared()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const turn = await engine().send(session, { message: textMessage(subject.scenarios.toolCall()) });
          const result = await engine().awaitTurn(turn);
          await events.until((event) => event.type === "turn.ended");
          const { items: requests } = await engine().modelRequests(session);

          expect(requests.map((request) => request.outcome)).toEqual(["tool_calls", "answered"]);
          const calls = (await transcriptOf(engine(), session)).filter((item) => item.type === "tool_call");
          expect(requests.flatMap((request) => request.callIds)).toEqual(calls.map((call) => call.callId));
          for (const request of requests) {
            expect(request).toMatchObject({ turn, model: subject.model });
            expect(Date.parse(request.endedAt)).toBeGreaterThanOrEqual(Date.parse(request.startedAt));
          }
          expect(announcedRequests(events.seen)).toEqual(requests);
          const firstRequestAt = events.seen.findIndex((event) => event.type === "model.request");
          const resultAt = events.seen.findIndex(
            (event) => event.type === "item.added" && event.item.type === "tool_result",
          );
          expect(firstRequestAt).toBeLessThan(resultAt);

          if (!subject.reportsTurnUsage) return;
          const turnUsage = (result as { usage: TurnUsage }).usage;
          const summed = summedUsage(requests);
          expect(summed).toEqual({ ...turnUsage, costUsd: summed.costUsd });
          expect(summed.costUsd ?? 0).toBeCloseTo(turnUsage.costUsd ?? 0);
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "failed and interrupted turns keep their requests, oldest first and in pages",
      async () => {
        if (!isDeclared()) return;
        const { fail, reportUsage } = subject.scenarios;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          await endedTurn(session, fail());
          const failed = (await engine().modelRequests(session)).items;
          const busyTurn = await engine().send(session, { message: textMessage(reportUsage()) });
          await events.until((event) => isAssistantItemAdded(event));
          await engine().interrupt(session);
          await engine().awaitTurn(busyTurn);
          await events.until((event) => event.type === "turn.ended" && event.turn === busyTurn);
          const all = (await engine().modelRequests(session)).items;

          expect(failed.length).toBeGreaterThan(0);
          for (const request of failed) {
            expect(request).toMatchObject({ outcome: "failed", error: expect.any(String), callIds: [] });
          }
          expect(all.slice(0, failed.length)).toEqual(failed);
          expect(all.slice(failed.length)).toMatchObject([{ turn: busyTurn, outcome: "interrupted" }]);
          expect(announcedRequests(events.seen)).toEqual(all);

          const firstPage = await engine().modelRequests(session, { limit: 1 });
          const rest = await engine().modelRequests(session, { cursor: firstPage.nextCursor! });
          expect([...firstPage.items, ...rest.items]).toEqual(all);
          expect(rest.nextCursor).toBeNull();
          expect(await engine().modelRequests(session, { skip: 1 })).toEqual(rest);
          expect(await engine().modelRequests(session, { skip: all.length })).toEqual({ items: [], nextCursor: null });
          const both = { skip: 1, cursor: firstPage.nextCursor! };
          expect(await rejectionOf(engine().modelRequests(session, both))).toMatchObject({ code: "invalid_input" });
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

function announcedRequests(events: readonly EngineEvent[]): ModelRequest[] {
  return events.flatMap((event) => (event.type === "model.request" ? [event.request] : []));
}

function summedUsage(requests: readonly ModelRequest[]): TurnUsage {
  const sum: TurnUsage = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };
  for (const { usage } of requests) {
    if (usage === null) continue;
    sum.inputTokens += usage.inputTokens;
    sum.outputTokens += usage.outputTokens;
    sum.cacheReadTokens += usage.cacheReadTokens;
    sum.cacheWriteTokens += usage.cacheWriteTokens;
    if (usage.costUsd !== null) sum.costUsd = (sum.costUsd ?? 0) + usage.costUsd;
  }
  return sum;
}
