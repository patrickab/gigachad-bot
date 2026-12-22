// Pure translation of the fork's records into contract shapes: session summaries, turn results, harnesses and the
// encoding of a `TurnId`. No I/O; the engine module fetches the records and calls these.
// - A summary's `thinking` is the model selection's `thinking` option; a value that is no contract level reads `null`
// - A `TurnId` holds the thread id and the fork's run id, so `awaitTurn` finds the run from the id alone, also
//   on another connection
// - The fork has no thread status of its own in a projection: it is derived from the thread's runs
// - A held run (queued with `queueHeld`) is ended, not active: the fork holds the queue after a provider failure
//   or a stop until a person resumes it, which nobody does for this engine. It answers `interrupted`, the result
//   of the cancellation that `turnControl.ts` sends the fork before the session's next turn
// - A completed run sent with an output schema answers its `output`, or fails `output_missing` / `output_invalid`
//   by whether it produced assistant text; the fork records only the value, so that fact is read by `threadRuns.ts`
//   and carried on the run (`T3RunWithFacts`) before its result is mapped
// - A completed run's usage is the sum of its provider turns' counts (provider turn -> run attempt -> run), read
//   by `threadRuns.ts` and carried on the run like the text fact; the fork's input count includes cache reads and
//   writes, the contract's does not. `null` unless every provider turn of the run has complete counts; no cost
//   reaches the wire, so `costUsd` is always `null`. Counts beyond the main agent (`otherUsage`) are not read
// - An active run's usage so far (`liveRunUsage`, for the run hooks' `onUsage`) is read from the provider turns' live
//   `tokenUsage` instead, the only counts the fork records before a provider turn ends
// - Run events may carry a copy of the run from before its output was submitted: `mergeRunUpdate` keeps the output
// - Per-turn context travels as records the message text references as `[label](t3-context://v1/<kind>/<id>)`, a
//   block of them appended after the text; the fork expands only that exact form into the harness's prompt (fork:
//   packages/shared/src/composerContextReferences.ts). `withContextReferences` writes it and
//   `withoutContextReferences` strips it again for the `user` item: references never leave the adapter
//   Trap: the fork drops a record it cannot decode (label over 200, payload JSON over 64 000) without an error
import {
  EngineError,
  type Capability,
  type ContextBlock,
  type Harness,
  type HarnessId,
  type Model,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TurnId,
  type TurnResult,
  type TurnUsage,
} from "harness-bridge";

import type { T3ProviderTurn, T3TurnTokenUsage, T3UsageRecords } from "./contextUsage";
import type {
  T3ContextRecord,
  T3MessageContext,
  T3ModelOptionDescriptor,
  T3ModelSelection,
  T3Provider,
  T3ProviderModel,
  T3ProviderThread,
  T3Run,
  T3RunStatus,
  T3Thread,
  T3ThreadProjection,
} from "./wireTypes";

const ACTIVE_RUN_STATUSES: ReadonlySet<T3RunStatus> = new Set([
  "preparing",
  "queued",
  "starting",
  "running",
  "waiting",
]);
const PI_DRIVER = "pi";
const PI_SESSION_FILE_ID = /_([^/_]+)\.jsonl$/;
/**
 * Option ids the fork uses for a model's reasoning level, one per agent (Pi `thinking`, Claude `effort`, Codex
 * `reasoningEffort`, ...). Mirrors the fork's `REASONING_EFFORT_OPTION_IDS` (client-runtime `threadExecution.ts`).
 */
const REASONING_OPTION_IDS: ReadonlySet<string> = new Set([
  "reasoningEffort",
  "effort",
  "reasoning",
  "variant",
  "reasoning_effort",
  "thinking_level",
  "thought_level",
  "thinking",
]);

/** The fork's hold flag of a queued run, read only here. */
type T3QueuedRun = T3Run & { queueHeld?: boolean };

/** A run with the facts its result depends on, each set where `isAssistantTextNeeded` / `isUsageNeeded` asked. */
export type T3RunWithFacts = T3Run & { hasAssistantText?: boolean; usage?: TurnUsage | null };
const THINKING_LEVELS: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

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

/** What a summary is made of; the harness's id is absent when unknown. */
export type SummarySource = { thread: T3Thread; runs: T3Run[]; harnessSessionId: string | undefined };

export function projectionSummary({ thread, runs, providerThreads }: T3ThreadProjection): SessionSummary {
  return toSessionSummary({ thread, runs, harnessSessionId: harnessSessionIdOf(thread, providerThreads) });
}

/** The harness's own id of the thread's session, `undefined` before the harness has started it. */
export function harnessSessionIdOf(thread: T3Thread, providerThreads: T3ProviderThread[]): string | undefined {
  const own = providerThreads.filter((providerThread) => providerThread.appThreadId === thread.id);
  const current = own.find((providerThread) => providerThread.id === thread.activeProviderThreadId) ?? own.at(-1);
  return current === undefined ? undefined : nativeSessionIdOf(current);
}

/** Pi's driver names a session by its file, `<time>_<session id>.jsonl`; every other driver by its id. */
export function nativeSessionIdOf({ nativeThreadRef }: T3ProviderThread): string | undefined {
  const nativeId = nativeThreadRef?.nativeId ?? undefined;
  if (nativeThreadRef?.driver !== PI_DRIVER) return nativeId;
  return nativeId?.match(PI_SESSION_FILE_ID)?.[1];
}

export function toSessionSummary({ thread, runs, harnessSessionId }: SummarySource): SessionSummary {
  if (thread.worktreePath === null) {
    throw new EngineError("unavailable", `Thread ${thread.id} has no workspace path`);
  }
  const summary: SessionSummary = {
    id: thread.id as SessionId,
    harness: thread.providerInstanceId as HarnessId,
    model: thread.modelSelection.model as ModelId,
    thinking: thinkingLevelOf(thread.modelSelection),
    workspace: thread.worktreePath,
    title: thread.title,
    createdAt: thread.createdAt,
    updatedAt: thread.updatedAt,
    status: sessionStatusOf(runs),
    archived: thread.archivedAt !== null,
    pinned: (thread.pinnedAt ?? null) !== null,
    ...(harnessSessionId === undefined ? {} : { harnessSessionId }),
  };
  const parent = thread.lineage.parentThreadId;
  return parent === null ? summary : { ...summary, parent: parent as SessionId };
}

/** The selection's reasoning option when it holds one of the contract's levels, else `null`. */
export function thinkingLevelOf(selection: T3ModelSelection): ThinkingLevel | null {
  const value = selection.options?.find((option) => isReasoningOptionId(option.id))?.value;
  return THINKING_LEVELS.find((level) => level === value) ?? null;
}

export function isReasoningOptionId(id: string): boolean {
  return REASONING_OPTION_IDS.has(id);
}

/**
 * The model's reasoning control as the fork's own UI finds it (`isReasoningSelect`): a select the agent marked
 * `reasoning`, or one with a known reasoning id.
 */
export function reasoningOptionOf(model: T3ProviderModel): T3ModelOptionDescriptor | undefined {
  return model.capabilities?.optionDescriptors.find(
    (option) => option.type === "select" && (option.role === "reasoning" || isReasoningOptionId(option.id)),
  );
}

/** `next` as a run event reports it, keeping the output `previous` already had. */
export function mergeRunUpdate(previous: T3Run | undefined, next: T3RunWithFacts): T3RunWithFacts {
  const output = next.output ?? previous?.output;
  return output === undefined ? next : { ...next, output };
}

/** Whether the run's result depends on `hasAssistantText` and the run does not carry it yet. */
export function isAssistantTextNeeded(run: T3RunWithFacts): boolean {
  const isUnansweredSchemaRun = run.outputSchema !== undefined && run.output === undefined;
  return run.status === "completed" && isUnansweredSchemaRun && run.hasAssistantText === undefined;
}

/** Whether the run completed and does not carry its usage yet. */
export function isUsageNeeded(run: T3RunWithFacts): boolean {
  return run.status === "completed" && run.usage === undefined;
}

type RunUsageRecords = Pick<T3UsageRecords, "providerTurns" | "attempts">;

const NO_TURN_USAGE: TurnUsage = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };

function providerTurnsOfRun(records: RunUsageRecords, runId: string): T3ProviderTurn[] {
  const attemptIds = new Set(records.attempts.filter((attempt) => attempt.runId === runId).map((attempt) => attempt.id));
  return records.providerTurns.filter((turn) => turn.runAttemptId != null && attemptIds.has(turn.runAttemptId));
}

/** The usage of run `runId` summed over its provider turns; `null` without complete counts for each of them. */
export function runTurnUsage(records: RunUsageRecords, runId: string): TurnUsage | null {
  const counts = providerTurnsOfRun(records, runId).map((turn) => turn.turnTokenUsage);
  const isEveryCountComplete = counts.length > 0 && counts.every((count) => count?.usageStatus === "complete");
  if (!isEveryCountComplete) return null;
  return (counts as T3TurnTokenUsage[]).map(toTurnUsage).reduce(sumTurnUsage);
}

/**
 * The usage of active run `runId` so far: the latest live counts of each of its provider turns, summed. A provider
 * turn's live counts are those of its latest model message; cache writes are not reported live and stay in the input.
 */
export function liveRunUsage(records: RunUsageRecords, runId: string): TurnUsage {
  return providerTurnsOfRun(records, runId).map(liveTurnUsage).reduce(sumTurnUsage, NO_TURN_USAGE);
}

function liveTurnUsage({ tokenUsage }: T3ProviderTurn): TurnUsage {
  if (tokenUsage === undefined) return NO_TURN_USAGE;
  const cacheReadTokens = tokenUsage.cachedInputTokens ?? 0;
  return {
    inputTokens: (tokenUsage.inputTokens ?? 0) - cacheReadTokens,
    outputTokens: tokenUsage.outputTokens ?? 0,
    cacheReadTokens,
    cacheWriteTokens: 0,
    costUsd: null,
  };
}

function toTurnUsage(count: T3TurnTokenUsage): TurnUsage {
  const cacheReadTokens = count.cachedInputTokens ?? 0;
  const cacheWriteTokens = count.cacheCreationTokens ?? 0;
  return {
    inputTokens: (count.inputTokens ?? 0) - cacheReadTokens - cacheWriteTokens,
    outputTokens: count.outputTokens ?? 0,
    cacheReadTokens,
    cacheWriteTokens,
    costUsd: null,
  };
}

function sumTurnUsage(total: TurnUsage, next: TurnUsage): TurnUsage {
  return {
    inputTokens: total.inputTokens + next.inputTokens,
    outputTokens: total.outputTokens + next.outputTokens,
    cacheReadTokens: total.cacheReadTokens + next.cacheReadTokens,
    cacheWriteTokens: total.cacheWriteTokens + next.cacheWriteTokens,
    costUsd: null,
  };
}

/** Whether the run has a result (`turnResultOf` answers one): it ended, or is held. */
export function isRunEnded(run: T3Run): boolean {
  return !isRunActive(run);
}

/**
 * The result of a run that has ended, or `undefined` while it is still active.
 * Throws for a run that `isAssistantTextNeeded` or `isUsageNeeded` and does not carry that fact.
 */
export function turnResultOf(run: T3RunWithFacts): TurnResult | undefined {
  switch (run.status) {
    case "completed":
      return completedResultOf(run);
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

function completedResultOf(run: T3RunWithFacts): TurnResult {
  const { usage } = run;
  if (usage === undefined) throw new Error(`Run ${run.id} was mapped without reading its usage`);
  if (run.output !== undefined) return { status: "completed", output: run.output.value, usage };
  if (run.outputSchema === undefined) return { status: "completed", usage };
  if (run.hasAssistantText === undefined) {
    throw new Error(`Run ${run.id} was mapped without reading whether it produced assistant text`);
  }
  return run.hasAssistantText
    ? { status: "failed", reason: "output_invalid", message: `Turn ${run.id} ended with text that is not JSON valid against its schema` }
    : { status: "failed", reason: "output_missing", message: `Turn ${run.id} ended without assistant text to read the output from` };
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

export function toModel(model: T3ProviderModel): Model {
  return { id: model.slug as ModelId, label: model.name, contextWindow: null, thinkingLevels: thinkingLevelsOf(model) };
}

/** The reasoning control's choices that are contract levels; others, such as Claude's `default`, are dropped. */
function thinkingLevelsOf(model: T3ProviderModel): ThinkingLevel[] {
  const offeredIds = new Set((reasoningOptionOf(model)?.options ?? []).map((option) => option.id));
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

const CONTEXT_KIND = "gigachad-context";
const CONTEXT_REFERENCE_SEPARATOR = "\n\n";
const CONTEXT_LABEL_MAX_CHARS = 200;
const CONTEXT_PAYLOAD_MAX_CHARS = 64_000;
const CONTEXT_MAX_RECORDS = 200;
const CONTEXT_REFERENCE = String.raw`\[[^[\]\n]*\]\(t3-context://v1/[^\s)]+\)`;
/** The block of references `withContextReferences` appends, at the end of a message text. */
const TRAILING_CONTEXT_REFERENCES = new RegExp(
  `(?:^|${CONTEXT_REFERENCE_SEPARATOR})${CONTEXT_REFERENCE}(?:\\n${CONTEXT_REFERENCE})*$`,
);

/** The message text referencing one record per block, and those records; rejects what the fork would drop. */
export function withContextReferences(
  text: string,
  blocks: readonly ContextBlock[],
): { text: string; context: T3MessageContext } {
  if (blocks.length > CONTEXT_MAX_RECORDS) {
    throw new EngineError("invalid_input", `A turn takes at most ${CONTEXT_MAX_RECORDS} context blocks, got ${blocks.length}`);
  }
  const records = blocks.map(toContextRecord);
  const references = records.map(
    (record) => `[${record.label}](t3-context://v1/${CONTEXT_KIND}/${record.contextId})`,
  );
  const separator = text === "" ? "" : CONTEXT_REFERENCE_SEPARATOR;
  return { text: `${text}${separator}${references.join("\n")}`, context: { version: 1, records } };
}

/** The text as it was sent, without the references `withContextReferences` appended. */
export function withoutContextReferences(text: string): string {
  return text.replace(TRAILING_CONTEXT_REFERENCES, "");
}

function toContextRecord(block: ContextBlock): T3ContextRecord {
  const payload = { label: block.label, text: block.text };
  if (JSON.stringify(payload).length > CONTEXT_PAYLOAD_MAX_CHARS) {
    throw new EngineError(
      "invalid_input",
      `Context block "${block.label}" exceeds ${CONTEXT_PAYLOAD_MAX_CHARS} characters as JSON`,
    );
  }
  const contextId = crypto.randomUUID();
  return { version: 1, contextId, label: referenceLabelOf(block.label), kind: CONTEXT_KIND, payload };
}

/** The label as a reference holds it: no brackets, backslashes or line breaks, within the fork's length. */
function referenceLabelOf(label: string): string {
  const cleaned = label.replace(/[[\]\\\r\n]/g, " ").replace(/\s+/g, " ").trim();
  if (cleaned.length <= CONTEXT_LABEL_MAX_CHARS) return cleaned;
  // Never end on the first half of a surrogate pair.
  return cleaned.slice(0, CONTEXT_LABEL_MAX_CHARS).replace(/[\uD800-\uDBFF]$/, "");
}

function parseJsonOrUndefined(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
