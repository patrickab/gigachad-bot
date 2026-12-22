// The t3 adapter's mapping of the fork's per-provider-turn token counts to a run's `TurnUsage` (pure, no server).
import { expect, test } from "bun:test";

import type { T3ProviderTurn, T3RunAttempt, T3TurnTokenUsage } from "../../src/t3/contextUsage";
import { runTurnUsage } from "../../src/t3/mapping";

const RUN_ID = "run-1";
const ATTEMPTS: T3RunAttempt[] = [
  { id: "attempt-1", runId: RUN_ID },
  { id: "attempt-2", runId: RUN_ID },
  { id: "attempt-other", runId: "run-other" },
];

function providerTurn(runAttemptId: string, turnTokenUsage?: T3TurnTokenUsage): T3ProviderTurn {
  return { id: crypto.randomUUID(), runAttemptId, turnTokenUsage };
}

function complete(inputTokens: number, outputTokens: number, cacheRead = 0, cacheWrite = 0): T3TurnTokenUsage {
  return {
    usageStatus: "complete",
    inputTokens,
    outputTokens,
    cachedInputTokens: cacheRead,
    cacheCreationTokens: cacheWrite,
  };
}

test("cache reads and writes are taken out of the input count; cost is null", () => {
  const providerTurns = [providerTurn("attempt-1", complete(100, 20, 30, 10))];
  expect(runTurnUsage({ providerTurns, attempts: ATTEMPTS }, RUN_ID)).toEqual({
    inputTokens: 60,
    outputTokens: 20,
    cacheReadTokens: 30,
    cacheWriteTokens: 10,
    costUsd: null,
  });
});

test("the provider turns of the run's attempts are summed, other runs' turns left out", () => {
  const providerTurns = [
    providerTurn("attempt-1", complete(100, 20, 30, 10)),
    providerTurn("attempt-2", complete(50, 5, 40)),
    providerTurn("attempt-other", complete(1000, 1000)),
  ];
  expect(runTurnUsage({ providerTurns, attempts: ATTEMPTS }, RUN_ID)).toEqual({
    inputTokens: 70,
    outputTokens: 25,
    cacheReadTokens: 70,
    cacheWriteTokens: 10,
    costUsd: null,
  });
});

test.each([
  ["no provider turn of the run", [providerTurn("attempt-other", complete(10, 1))]],
  ["a provider turn without counts", [providerTurn("attempt-1", complete(10, 1)), providerTurn("attempt-2")]],
  ["partial counts", [providerTurn("attempt-1", { usageStatus: "partial", inputTokens: 10 })]],
  ["unavailable counts", [providerTurn("attempt-1", { usageStatus: "unavailable" })]],
])("%s gives null", (_case, providerTurns) => {
  expect(runTurnUsage({ providerTurns, attempts: ATTEMPTS }, RUN_ID)).toBeNull();
});
