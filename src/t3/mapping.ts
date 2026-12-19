// Pure translation of the fork's records into contract shapes: session summaries, turn results, harnesses and the
// encoding of a `TurnId`. No I/O; the engine module fetches the records and calls these.
// - A `TurnId` holds the thread id and the fork's run id, so `awaitTurn` finds the run from the id alone, also
//   on another connection
// - The fork has no thread status of its own in a projection: it is derived from the thread's runs
// - A held run (queued with `queueHeld`) is ended, not active: the fork holds the queue after a provider failure
//   or a stop until a person resumes it, which nobody does for this engine. It answers `interrupted`, the result
//   of the cancellation that `turnControl.ts` sends the fork before the session's next turn
import {
  EngineError,
  type Capability,
  type Harness,
  type HarnessId,
  type Model,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TurnId,
  type TurnResult,
} from "harness-bridge";

import type { T3Provider, T3ProviderModel, T3Run, T3RunStatus, T3ThreadProjection } from "./wireTypes";

const ACTIVE_RUN_STATUSES: ReadonlySet<T3RunStatus> = new Set([
  "preparing",
  "queued",
  "starting",
  "running",
  "waiting",
]);
const THINKING_OPTION_ID = "thinking";

/** The fork's hold flag of a queued run, read only here. */
type T3QueuedRun = T3Run & { queueHeld?: boolean };
const THINKING_LEVELS: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh"];

export type RunReference = { threadId: string; runId: string };

export function encodeTurnId(run: RunReference): TurnId {
  return JSON.stringify([run.threadId, run.runId]) as TurnId;
}

/** Rejects `not_found` for a string no `encodeTurnId` made. */
export function decodeTurnId(turn: TurnId): RunReference {
  const parts = parseJsonOrUndefined(turn);
  const isRunReference =
    Array.isArray(parts) && parts.length === 2 && parts.every((part) => typeof part === "string");
  if (!isRunReference) throw new EngineError("not_found", `Unknown turn ${turn}`);
  return { threadId: parts[0], runId: parts[1] };
}

/** A run that holds the session: running, or queued to run by itself. */
export function isRunActive(run: T3Run): boolean {
  return ACTIVE_RUN_STATUSES.has(run.status) && !isRunHeld(run);
}

/** A queued run the fork keeps from starting until someone resumes or cancels the queue. */
export function isRunHeld(run: T3Run): boolean {
  return run.status === "queued" && (run as T3QueuedRun).queueHeld === true;
}

export function toSessionSummary({ thread, runs }: T3ThreadProjection): SessionSummary {
  if (thread.worktreePath === null) {
    throw new EngineError("unavailable", `Thread ${thread.id} has no workspace path`);
  }
  const summary: SessionSummary = {
    id: thread.id as SessionId,
    harness: thread.providerInstanceId as HarnessId,
    model: thread.modelSelection.model as ModelId,
    workspace: thread.worktreePath,
    title: thread.title,
    createdAt: thread.createdAt,
    updatedAt: thread.updatedAt,
    status: sessionStatusOf(runs),
    archived: thread.archivedAt !== null,
    pinned: (thread.pinnedAt ?? null) !== null,
  };
  const parent = thread.lineage.parentThreadId;
  return parent === null ? summary : { ...summary, parent: parent as SessionId };
}

/** The result of a run that has ended, or `undefined` while it is still active. */
export function turnResultOf(run: T3Run): TurnResult | undefined {
  switch (run.status) {
    case "completed":
      // pi-bare reports no token counts to the fork's run.
      return { status: "completed", usage: null };
    case "failed":
      return { status: "failed", reason: "error", message: `Turn ${run.id} failed` };
    case "interrupted":
    case "cancelled":
    case "rolled_back":
      return { status: "interrupted" };
    case "queued":
      return isRunHeld(run) ? { status: "interrupted" } : undefined;
    default:
      return undefined;
  }
}

/** A provider instance as a harness; the fork's model list carries no context window. */
export function toHarness(provider: T3Provider, capabilities: ReadonlySet<Capability>): Harness {
  return {
    id: provider.instanceId as HarnessId,
    label: provider.displayName ?? provider.instanceId,
    capabilities,
    models: provider.models.map(toModel),
  };
}

function toModel(model: T3ProviderModel): Model {
  return { id: model.slug as ModelId, label: model.name, contextWindow: null, thinkingLevels: thinkingLevelsOf(model) };
}

function thinkingLevelsOf(model: T3ProviderModel): ThinkingLevel[] {
  const thinkingOption = model.capabilities?.optionDescriptors.find((option) => option.id === THINKING_OPTION_ID);
  const offeredIds = new Set((thinkingOption?.options ?? []).map((option) => option.id));
  return THINKING_LEVELS.filter((level) => offeredIds.has(level));
}

function sessionStatusOf(runs: T3Run[]): SessionSummary["status"] {
  if (runs.some(isRunActive)) return "running";
  const latestRun = runs.reduce<T3Run | undefined>(
    (latest, run) => (latest === undefined || run.ordinal > latest.ordinal ? run : latest),
    undefined,
  );
  return latestRun?.status === "failed" ? "failed" : "idle";
}

function parseJsonOrUndefined(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
