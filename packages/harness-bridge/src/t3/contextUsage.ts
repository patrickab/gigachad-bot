// A session's context usage on the t3 fork: the token usage the fork records on each provider turn when it finalizes.
// - The latest record (by its `updatedAt`) is the session's usage; none before the first turn answers zero tokens
// - Trap: a rewind keeps the later runs (status `rolled_back`) and their provider turns with their usage in the
//   projection, so provider turns of rolled back runs (linked through their run attempt) are left out
// - Trap: the provider thread's own `contextUsage` lags a turn behind for `pi-bare`, so it is never read
// - `sessionContextUsage` is the one rule which provider turns count; `events.ts` derives its `context.usage` events
//   with it from the same records kept from the stream, so an event equals what `contextUsage` answers
// - Declares the capabilities it supports in `CAPABILITIES`; `engine.ts` assembles the engine's set from it
// - Also declares the provider turn's per-turn counts (`turnTokenUsage`), which `mapping.ts` sums into a turn's usage
// Works with `engine.ts` (delegates here), `events.ts`, `mapping.ts` and `wire.ts`.
import type { Capability, ContextUsage, SessionId } from "harness-bridge";

import { translatingWireErrors } from "./errors";
import type { Wire } from "./wire";
import type { T3Run } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["contextUsage"]);

/**
 * The fork's live token usage of one provider turn, as far as the adapter reads it. The counts are those of the
 * latest model message (Codex: its `last` bucket); `inputTokens` includes `cachedInputTokens`. Only `mapping.ts`'s
 * live run usage reads the counts.
 */
export type T3TokenUsage = {
  usedTokens: number;
  maxTokens?: number | null;
  inputTokens?: number;
  cachedInputTokens?: number;
  outputTokens?: number;
  updatedAt: string;
};

/**
 * The fork's token counts of one provider turn, as far as `mapping.ts` reads them (fork: providerRuntime.ts).
 * `inputTokens` includes cache reads (`cachedInputTokens`) and writes (`cacheCreationTokens`); both counts are
 * present when `usageStatus` is `complete`.
 */
export type T3TurnTokenUsage = {
  usageStatus: "complete" | "partial" | "unavailable";
  inputTokens?: number;
  outputTokens?: number;
  cachedInputTokens?: number;
  cacheCreationTokens?: number;
};

/** The fork's provider turn, as far as this module and `mapping.ts` read it. */
export type T3ProviderTurn = {
  id: string;
  runAttemptId?: string | null;
  tokenUsage?: T3TokenUsage;
  turnTokenUsage?: T3TurnTokenUsage;
};

/** The fork's run attempt, as far as this module reads it. */
export type T3RunAttempt = { id: string; runId: string };

/** The thread's records a session's context usage is derived from. */
export type T3UsageRecords = {
  providerTurns: T3ProviderTurn[];
  attempts: T3RunAttempt[];
  runs: Pick<T3Run, "id" | "status">[];
};

/** Rejects `not_found` for an unknown session. */
export async function contextUsage(wire: Wire, id: SessionId): Promise<ContextUsage> {
  const records = await translatingWireErrors(
    wire.call<T3UsageRecords>("orchestration.getThreadProjection", {
      threadId: id,
      fields: ["providerTurns", "attempts", "runs"],
    }),
  );
  return sessionContextUsage(records);
}

/** The latest token usage of the provider turns no rewind rolled back. */
export function sessionContextUsage(records: T3UsageRecords): ContextUsage {
  return toContextUsage(latestTokenUsage(providerTurnsNotRolledBack(records)));
}

function providerTurnsNotRolledBack({ providerTurns, attempts, runs }: T3UsageRecords): T3ProviderTurn[] {
  const rolledBackRunIds = new Set(runs.filter((run) => run.status === "rolled_back").map((run) => run.id));
  const rolledBackAttemptIds = new Set(
    attempts.filter((attempt) => rolledBackRunIds.has(attempt.runId)).map((attempt) => attempt.id),
  );
  const isRolledBack = (turn: T3ProviderTurn) =>
    turn.runAttemptId != null && rolledBackAttemptIds.has(turn.runAttemptId);
  return providerTurns.filter((turn) => !isRolledBack(turn));
}

/** The most recently recorded token usage of `providerTurns`, `null` when none has one. */
function latestTokenUsage(providerTurns: T3ProviderTurn[]): T3TokenUsage | null {
  let latest: T3TokenUsage | null = null;
  for (const { tokenUsage } of providerTurns) {
    if (tokenUsage !== undefined && isNewerTokenUsage(tokenUsage, latest)) latest = tokenUsage;
  }
  return latest;
}

function isNewerTokenUsage(candidate: T3TokenUsage, current: T3TokenUsage | null): boolean {
  return current === null || Date.parse(candidate.updatedAt) > Date.parse(current.updatedAt);
}

/** `null` (no turn recorded yet) is zero tokens of an unknown window. */
function toContextUsage(tokenUsage: T3TokenUsage | null): ContextUsage {
  if (tokenUsage === null) return { usedTokens: 0, windowTokens: null };
  return { usedTokens: tokenUsage.usedTokens, windowTokens: tokenUsage.maxTokens ?? null };
}
