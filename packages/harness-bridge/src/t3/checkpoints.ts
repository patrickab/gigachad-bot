// Checkpoints on the t3 fork: listing them, rewinding to one, forking from one and diffing between them.
// - A checkpoint is the fork's record of a completed run's workspace snapshot (status `ready`); its id is the
//   fork's checkpoint id verbatim. The baseline record (no run) and records of rolled-back runs are not listed
// - The fork captures a run's checkpoint shortly after the run completes: listing waits until every completed
//   run names its checkpoint, so a turn that `awaitTurn` saw complete is always listed
// - `rewind` subscribes before it dispatches `checkpoint.rollback` (files restored unless `restoreFiles` is false) and resolves on the
//   `provider-thread.updated` the fork commits once transcript and workspace are back
// - `diff` asks the fork for one patch over a run-count range and splits it into one `FileDiff` per file
// - A forked thread shares the workspace of its source; the fork then refuses a file-restoring rewind of either,
//   but a conversation-only one (`restoreFiles: false`) works there (read from the fork's CheckpointRollbackService, not run)
// - A forked thread does not inherit its source's agent definition: `fork` PUTs the source's for the new thread id
//   before dispatching, and rejects `unsupported` when this connection does not hold the source's definition
// - Declares the capabilities it supports in `CAPABILITIES` (`fileRestore` with `checkpoints`: the fork restores files);
//   `engine.ts` assembles the engine's set from it
// - The captured projection and the rollback are shared with `removeTurn.ts`, which rolls back by turn
// Works with `engine.ts` (delegates here), `threadRuns.ts` (following the thread), `mapping.ts` (shapes),
// `agentDefinition.ts` (the definitions a fork copies).
import {
  EngineError,
  type Capability,
  type Checkpoint,
  type CheckpointId,
  type FileDiff,
  type SessionId,
  type SessionSummary,
} from "harness-bridge";

import type { ThreadDefinitions } from "./agentDefinition";
import { translatingWireErrors } from "./errors";
import { encodeTurnId, projectionSummary } from "./mapping";
import { subscribeThread, watchThreadRuns } from "./threadRuns";
import type { Wire } from "./wire";
import { SUMMARY_FIELDS, type T3Run, type T3Thread, type T3ThreadProjection } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["checkpoints", "fileRestore", "fork", "diffs"]);

// `server` does not release the fork's held queues the way a UI source (`web`) does.
const COMMAND_ORIGIN = { createdBy: "user", creationSource: "server" } as const;
const BASELINE_RUN_COUNT = 0;

/** The fork's checkpoint record, as far as the adapter reads it; the baseline has no run and ordinal 0. */
export type T3Checkpoint = {
  id: string;
  scopeId: string;
  runId: string | null;
  appRunOrdinal: number | null;
  ordinalWithinScope: number;
  status: "ready" | "missing" | "error" | "stale";
  capturedAt: string;
};

/** A run with the checkpoint the fork captured for it, `null` until captured. */
type T3RunWithCheckpoint = T3Run & { checkpointId: string | null };

export type T3CheckpointProjection = { thread: T3Thread; runs: T3Run[]; checkpoints: T3Checkpoint[] };

type T3RollbackThread = { rollbackFailure?: { requestId: string; message: string } | null };

/** A listed checkpoint with what the fork needs to rewind or diff to it. */
type RestorableCheckpoint = T3Checkpoint & { runId: string; appRunOrdinal: number };

export async function checkpoints(wire: Wire, id: SessionId): Promise<Checkpoint[]> {
  const restorable = await restorableCheckpoints(wire, id);
  return restorable.map((checkpoint) => ({
    id: checkpoint.id as CheckpointId,
    turn: encodeTurnId({ threadId: id, runId: checkpoint.runId }),
    at: checkpoint.capturedAt,
  }));
}

export async function rewind(
  wire: Wire,
  id: SessionId,
  checkpointId: CheckpointId,
  { restoreFiles = true }: { restoreFiles?: boolean } = {},
): Promise<void> {
  const target = findCheckpoint(await restorableCheckpoints(wire, id), checkpointId);
  await rollbackTo(wire, id, target, restoreFiles);
}

/** Rolls the session back to `target` and resolves once the fork has restored transcript (and files when asked). */
export async function rollbackTo(
  wire: Wire,
  id: SessionId,
  target: Pick<T3Checkpoint, "id" | "scopeId">,
  restoreFiles: boolean,
): Promise<void> {
  const commandId = crypto.randomUUID();
  const rollback = () =>
    wire.call("orchestration.dispatchCommand", {
      type: "checkpoint.rollback",
      commandId,
      threadId: id,
      scopeId: target.scopeId,
      checkpointId: target.id,
      restoreFiles,
    });
  await translatingWireErrors(awaitRollback(wire, id, commandId, target.id, rollback));
}

export async function fork(
  wire: Wire,
  definitions: ThreadDefinitions,
  id: SessionId,
  checkpointId?: CheckpointId,
): Promise<SessionSummary> {
  // Also proves the session exists: the fork's own refusal of an unknown source carries no tag of its own.
  const restorable = await restorableCheckpoints(wire, id);
  const sourcePoint =
    checkpointId === undefined
      ? { type: "latest_stable" }
      : { type: "checkpoint", checkpointId: findCheckpoint(restorable, checkpointId).id };
  const forkId = crypto.randomUUID();
  await definitions.copy(id, forkId);
  await translatingWireErrors(
    wire.call("orchestration.dispatchCommand", {
      ...COMMAND_ORIGIN,
      type: "thread.fork",
      commandId: crypto.randomUUID(),
      sourceThreadId: id,
      targetThreadId: forkId,
      sourcePoint,
    }),
  );
  const projection = await translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId: forkId, fields: SUMMARY_FIELDS }),
  );
  return projectionSummary(projection);
}

export async function diff(
  wire: Wire,
  id: SessionId,
  range: { from?: CheckpointId; to?: CheckpointId } = {},
): Promise<FileDiff[]> {
  const restorable = await restorableCheckpoints(wire, id);
  const latest = restorable.at(-1);
  if (latest === undefined) return [];
  const runCountAt = (checkpointId: CheckpointId | undefined, fallback: number) =>
    checkpointId === undefined ? fallback : findCheckpoint(restorable, checkpointId).appRunOrdinal;
  const turnDiff = await translatingWireErrors(
    wire.call<{ diff: string }>("orchestration.getTurnDiff", {
      threadId: id,
      fromTurnCount: runCountAt(range.from, BASELINE_RUN_COUNT),
      toTurnCount: runCountAt(range.to, latest.appRunOrdinal),
    }),
  );
  return splitUnifiedPatch(turnDiff.diff);
}

/** The session's runs and checkpoint records (the baseline too), read once every completed run has its checkpoint. */
export async function capturedCheckpointProjection(wire: Wire, id: SessionId): Promise<T3CheckpointProjection> {
  await watchThreadRuns(wire, id, (runs) => {
    const completedRuns = [...runs.values()].filter((run) => run.status === "completed");
    const isEveryCheckpointCaptured = completedRuns.every((run) => (run as T3RunWithCheckpoint).checkpointId !== null);
    return isEveryCheckpointCaptured ? true : undefined;
  });
  return translatingWireErrors(
    wire.call<T3CheckpointProjection>("orchestration.getThreadProjection", {
      threadId: id,
      fields: ["runs", "checkpoints"],
    }),
  );
}

/** The session's checkpoints a rewind can return to, oldest first, once every completed run has one. */
async function restorableCheckpoints(wire: Wire, id: SessionId): Promise<RestorableCheckpoint[]> {
  const projection = await capturedCheckpointProjection(wire, id);
  const completedRunIds = new Set(projection.runs.filter((run) => run.status === "completed").map((run) => run.id));
  const isRestorable = (checkpoint: T3Checkpoint): checkpoint is RestorableCheckpoint =>
    checkpoint.status === "ready" &&
    checkpoint.runId !== null &&
    checkpoint.appRunOrdinal !== null &&
    completedRunIds.has(checkpoint.runId);
  return projection.checkpoints.filter(isRestorable).sort((left, right) => left.appRunOrdinal - right.appRunOrdinal);
}

function findCheckpoint(restorable: RestorableCheckpoint[], checkpointId: CheckpointId): RestorableCheckpoint {
  const checkpoint = restorable.find((candidate) => candidate.id === checkpointId);
  if (checkpoint === undefined) throw new EngineError("not_found", `Unknown checkpoint ${checkpointId}`);
  return checkpoint;
}

/**
 * Runs `dispatchRollback` on a live subscription of the thread and resolves once the fork has rolled back.
 * The fork commits `provider-thread.updated` after it restored the files and the conversation; a failure shows
 * as the thread's `rollbackFailure` for this command.
 */
async function awaitRollback(
  wire: Wire,
  threadId: string,
  commandId: string,
  checkpointId: string,
  dispatchRollback: () => Promise<unknown>,
): Promise<void> {
  let isRollbackRequested = false;
  for await (const item of subscribeThread(wire, threadId)) {
    if (item.kind === "snapshot") {
      await dispatchRollback();
      continue;
    }
    if (item.kind !== "event") continue;
    const { type, payload } = item.event;
    if (type === "checkpoint.rollback-requested" && (payload as { checkpointId: string }).checkpointId === checkpointId) {
      isRollbackRequested = true;
    } else if (type === "thread.metadata-updated") {
      const failure = (payload as T3RollbackThread).rollbackFailure;
      if (failure?.requestId === commandId) throw new EngineError("unavailable", `Rewind failed: ${failure.message}`);
    } else if (type === "provider-thread.updated" && isRollbackRequested) {
      return;
    }
  }
  throw new EngineError("unavailable", `The fork ended the subscription of thread ${threadId}`);
}

/** One `FileDiff` per file section of a git unified patch. */
export function splitUnifiedPatch(patch: string): FileDiff[] {
  const fileSections = patch.split(/^(?=diff --git )/m).filter((section) => section.startsWith("diff --git "));
  return fileSections.map(toFileDiff);
}

function toFileDiff(section: string): FileDiff {
  const lines = section.split("\n");
  const valueAfter = (prefix: string) => lines.find((line) => line.startsWith(prefix))?.slice(prefix.length);
  const [headerOldPath, headerNewPath] = headerPathsOf(lines[0]!);
  const renamedFrom = valueAfter("rename from ");
  if (renamedFrom !== undefined) {
    const renamedTo = valueAfter("rename to ") ?? headerNewPath;
    return { path: renamedTo, oldPath: renamedFrom, status: "renamed", patch: section };
  }
  if (valueAfter("new file mode") !== undefined) {
    return { path: valueAfter("+++ b/") ?? headerNewPath, status: "added", patch: section };
  }
  if (valueAfter("deleted file mode") !== undefined) {
    return { path: valueAfter("--- a/") ?? headerOldPath, status: "deleted", patch: section };
  }
  return { path: valueAfter("+++ b/") ?? headerNewPath, status: "modified", patch: section };
}

/** The old and new path of `diff --git a/<old> b/<new>`; the paths of an unchanged name are equal halves. */
function headerPathsOf(header: string): [string, string] {
  const paths = header.slice("diff --git a/".length);
  const separatorIndex = paths.lastIndexOf(" b/");
  return [paths.slice(0, separatorIndex), paths.slice(separatorIndex + " b/".length)];
}
