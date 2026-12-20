// Removing a turn on the t3 fork (`removeTurn`, capability `checkpoints`): a rollback to the checkpoint before it.
// - The checkpoint before a turn is its predecessor run's; before the first turn it is the fork's baseline record
//   (no run, ordinal 0 in its scope). Cancelled runs never ran, so they are no predecessor
// - Answers the turn and every later run not already rolled back, oldest first; `dryRun` answers the same and
//   dispatches nothing
// - Rejects in this order: `unsupported` (harness lacks `checkpoints`), `not_found` (session, or a turn not among its
//   runs or already rolled back), `conflict` (not a dry run while a run is active, read before dispatch: the fork's
//   rollback failure carries no tag), `unavailable` (no restorable checkpoint before the turn, dry run too)
// - Restorable: `ready`; with `restoreFiles: false` also `missing` / `error`, as the fork's rollback accepts
// Works with `engine.ts` (delegates here), `turnControl.ts` (the capability check), `checkpoints.ts` (the
// captured checkpoint records and the rollback itself), `mapping.ts` (turn ids, active runs).
import { EngineError, type Capability, type SessionId, type TurnId } from "harness-bridge";

import { capturedCheckpointProjection, rollbackTo, type T3Checkpoint } from "./checkpoints";
import { decodeTurnId, encodeTurnId, isRunActive } from "./mapping";
import { requireSessionCapability, type HarnessCapabilities } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Run } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set();

const BASELINE_ORDINAL_WITHIN_SCOPE = 0;
const CONVERSATION_ONLY_STATUSES: ReadonlySet<T3Checkpoint["status"]> = new Set(["ready", "missing", "error"]);

export async function removeTurn(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  turn: TurnId,
  { dryRun = false, restoreFiles = true }: { dryRun?: boolean; restoreFiles?: boolean } = {},
): Promise<TurnId[]> {
  await requireSessionCapability(wire, capabilitiesOf, id, "checkpoints");
  const { runs, checkpoints } = await capturedCheckpointProjection(wire, id);
  const keptRuns = runs.filter((run) => run.status !== "rolled_back").sort((left, right) => left.ordinal - right.ordinal);
  const target = findTurnRun(keptRuns, id, turn);
  if (!dryRun && keptRuns.some(isRunActive)) {
    throw new EngineError("conflict", `Session ${id} is running a turn; removeTurn needs it idle`);
  }
  const checkpointBefore = findCheckpointBefore(keptRuns, checkpoints, target, restoreFiles);
  const droppedTurns = keptRuns
    .filter((run) => run.ordinal >= target.ordinal)
    .map((run) => encodeTurnId({ threadId: id, runId: run.id }));
  if (!dryRun) await rollbackTo(wire, id, checkpointBefore, restoreFiles);
  return droppedTurns;
}

function findTurnRun(keptRuns: T3Run[], id: SessionId, turn: TurnId): T3Run {
  const { threadId, runId } = decodeTurnId(turn);
  const run = threadId === id ? keptRuns.find((candidate) => candidate.id === runId) : undefined;
  if (run === undefined) throw new EngineError("not_found", `Turn ${turn} is not in session ${id}`);
  return run;
}

/** The checkpoint a rollback must return to so that `target` and every later run are dropped. */
function findCheckpointBefore(
  keptRuns: T3Run[],
  checkpoints: T3Checkpoint[],
  target: T3Run,
  restoreFiles: boolean,
): T3Checkpoint {
  const predecessor = keptRuns.findLast((run) => run.ordinal < target.ordinal && run.status !== "cancelled");
  const candidates =
    predecessor === undefined
      ? checkpoints.filter(isBaseline).sort((left, right) => left.capturedAt.localeCompare(right.capturedAt))
      : checkpoints.filter((checkpoint) => checkpoint.runId === predecessor.id);
  const checkpoint = candidates[0];
  const position = predecessor === undefined ? "the session's start" : `run ${predecessor.id}`;
  if (checkpoint === undefined) {
    throw new EngineError("unavailable", `No checkpoint was captured at ${position}`);
  }
  if (!isRestorable(checkpoint, restoreFiles)) {
    const restoredParts = restoreFiles ? "files and conversation" : "conversation";
    throw new EngineError("unavailable", `The checkpoint at ${position} is ${checkpoint.status}: its ${restoredParts} cannot be restored`);
  }
  return checkpoint;
}

function isBaseline(checkpoint: T3Checkpoint): boolean {
  return checkpoint.runId === null && checkpoint.ordinalWithinScope === BASELINE_ORDINAL_WITHIN_SCOPE;
}

function isRestorable(checkpoint: T3Checkpoint, restoreFiles: boolean): boolean {
  return restoreFiles ? checkpoint.status === "ready" : CONVERSATION_ONLY_STATUSES.has(checkpoint.status);
}
