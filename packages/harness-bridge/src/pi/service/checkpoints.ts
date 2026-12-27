// A session's checkpoints, one per ended turn of its active branch, and rewinding to one of them or removing turns.
// Only the conversation moves: no workspace file is restored and no line of the session file is removed.
import { EngineError, type Checkpoint, type CheckpointId, type SessionId, type TurnId } from "harness-bridge";

import { decodeCheckpointId, decodeTurnId, encodeCheckpointId } from "../ids";
import { REWIND_COMMAND, REWIND_RECORD_TYPE, type RewindCommandInput } from "../piExtension";
import { activeBranch, type PiEntry } from "../sessionFile";
import { readConversation, TURN_MARKER_TYPE } from "../transcriptItems";
import { CHECKPOINT_METHODS, OPERATIONS, type RemoveTurnInput, type RewindInput } from "../wire/operations";
import { isPlainObject } from "../../values";
import type { Sessions } from "./sessions";
import type { OperationGroup } from "./sessionMethods";

/** A checkpoint and the conversation up to the end of its turn, root first. */
export type CheckpointCut = {
  checkpoint: Checkpoint;
  /** Root first; its last entry is the last entry of the checkpoint's turn. */
  conversation: PiEntry[];
};

type TurnEnd = { checkpoint: Checkpoint; lastEntryIndex: number };

/** How many entries of `branch` a rewind keeps; throws when its target is not on the branch. */
type KeptLengthOf = (branch: readonly PiEntry[]) => number;

/** The `navigateTree` target that leaves the leaf on `leafId` (`null`: no entry). */
type LeafMove = { target: string; leafId: string | null };

const checkpoints: OperationGroup = {
  ...OPERATIONS.checkpoints,
  register: ({ service, sessions }) => {
    service.registerMethod(CHECKPOINT_METHODS.checkpoints, async (input) => {
      const branch = await activeBranchOf(sessions, input.id);
      return checkpointsOf(input.id, branch, sessions.runningTurnOf(input.id)?.key);
    });
    service.registerMethod(CHECKPOINT_METHODS.rewind, (input) => rewind(sessions, input));
    service.registerMethod(CHECKPOINT_METHODS.removeTurn, (input) => removeTurn(sessions, input));
  },
};

export default checkpoints;

async function rewind(sessions: Sessions, { id, checkpoint, restoreFiles }: RewindInput): Promise<void> {
  requireConversationOnly(restoreFiles);
  const keptLengthOf: KeptLengthOf = (branch) => cutOfCheckpoint(id, branch, checkpoint).conversation.length;
  await rewindBranch(sessions, id, keptLengthOf);
}

/** Removes `turn` and every later one; answers their ids, oldest first. */
async function removeTurn(sessions: Sessions, input: RemoveTurnInput): Promise<TurnId[]> {
  const { id, turn, dryRun = false, restoreFiles } = input;
  if (!dryRun) requireConversationOnly(restoreFiles);
  const { session, key } = decodeTurnId(turn);
  const unknownTurn = new EngineError("not_found", `Session ${id} has no turn ${turn} on its active branch`);
  if (session !== id) throw unknownTurn;
  requireIdle(sessions, id);

  const turns = readConversation(id, await activeBranchOf(sessions, id)).turns();
  const position = turns.findIndex((candidate) => candidate.key === key);
  if (position === -1) throw unknownTurn;
  const removedTurns = turns.slice(position).map((removed) => removed.id);
  if (dryRun) return removedTurns;

  await rewindBranch(sessions, id, (branch) => {
    const startIndex = turnStartIndices(branch, new Set([key])).get(key);
    if (startIndex === undefined) throw unknownTurn;
    return startIndex;
  });
  return removedTurns;
}

function requireConversationOnly(restoreFiles: boolean | undefined): void {
  if (restoreFiles === false) return;
  const message = "pi-bare restores no workspace files: rewind and removeTurn need restoreFiles: false";
  throw new EngineError("unsupported", message, "fileRestore");
}

function requireIdle(sessions: Sessions, id: SessionId): void {
  if (sessions.runningTurnOf(id) === undefined) return;
  throw new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
}

async function rewindBranch(sessions: Sessions, id: SessionId, keptLengthOf: KeptLengthOf): Promise<void> {
  requireIdle(sessions, id);
  // Rejects a bad target before a Pi process starts; the file is read again under the writer lock
  keptLengthOf(await activeBranchOf(sessions, id));
  await sessions.writeThroughPi(id, async (live) => {
    requireIdle(sessions, id);
    const branch = await activeBranchOf(sessions, id);
    const keptLength = keptLengthOf(branch);
    if (keptLength === branch.length) return;

    const move = leafMoveOf(branch, keptLength);
    const command: RewindCommandInput = { target: move.target, request: crypto.randomUUID() };
    await live.request({ type: "prompt", message: `/${REWIND_COMMAND} ${JSON.stringify(command)}` });
    // Pi emits the record's `entry_appended` before it answers the command: taken once the events before now are.
    await live.inEventOrder(async () => {});
    await requireLeafMoved(sessions, live.file, command.request, move.leafId);
  });
  await sessions.announceSession(id);
}

function leafMoveOf(branch: readonly PiEntry[], keptLength: number): LeafMove {
  const leaf = branch[keptLength - 1];
  const next = branch[keptLength]!;
  if (leaf !== undefined && !isLeftAtParent(leaf)) return { target: leaf.id, leafId: leaf.id };
  if (isLeftAtParent(next)) return { target: next.id, leafId: leaf?.id ?? null };
  // An idle injection between two such entries cannot stay: the leaf ends on its parent
  if (leaf !== undefined) return { target: leaf.id, leafId: leaf.parentId };
  throw new EngineError(
    "unavailable",
    `No move of Pi's tree leaves the session without entries: its first entry is a ${next.type}`,
  );
}

// Pi's `navigateTree` stops at the parent of such an entry
function isLeftAtParent(entry: PiEntry): boolean {
  const isUserMessage = entry.type === "message" && entry.message.role === "user";
  return isUserMessage || entry.type === "custom_message";
}

async function requireLeafMoved(sessions: Sessions, file: string, request: string, leafId: string | null): Promise<void> {
  const { entries } = await sessions.sessionFiles.read(file);
  const leaf = entries.at(-1);
  const isRewindRecord =
    leaf?.type === "custom" &&
    leaf.customType === REWIND_RECORD_TYPE &&
    isPlainObject(leaf.data) &&
    leaf.data.request === request;
  if (isRewindRecord && leaf.parentId === leafId) return;
  throw new EngineError("unavailable", `Pi did not move the leaf of session file ${file} to entry ${leafId}`);
}

/** Oldest first; the running turn has none. */
export function checkpointsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey?: string): Checkpoint[] {
  return turnEndsOf(session, branch, runningTurnKey).map((turnEnd) => turnEnd.checkpoint);
}

/** Throws `not_found` unless `checkpoint` ends a turn of this session's `branch`. */
export function cutOfCheckpoint(
  session: SessionId,
  branch: readonly PiEntry[],
  checkpoint: CheckpointId,
  runningTurnKey?: string,
): CheckpointCut {
  const reference = decodeCheckpointId(checkpoint);
  const turnEnd =
    reference.session === session
      ? turnEndsOf(session, branch, runningTurnKey).find((candidate) => candidate.checkpoint.id === checkpoint)
      : undefined;
  if (turnEnd === undefined) throw new EngineError("not_found", `Session ${session} has no checkpoint ${checkpoint}`);
  return { checkpoint: turnEnd.checkpoint, conversation: branch.slice(0, turnEnd.lastEntryIndex + 1) };
}

function turnEndsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey: string | undefined): TurnEnd[] {
  const turns = readConversation(session, branch).turns();
  const startIndexByKey = turnStartIndices(branch, new Set(turns.map((turn) => turn.key)));
  const turnEnds: TurnEnd[] = [];
  for (const [position, turn] of turns.entries()) {
    if (turn.key === runningTurnKey) continue;
    const nextTurn = turns[position + 1];
    const lastEntryIndex = nextTurn === undefined ? branch.length - 1 : startIndexByKey.get(nextTurn.key)! - 1;
    const lastEntry = branch[lastEntryIndex]!;
    const checkpoint = { id: encodeCheckpointId(session, turn.key), turn: turn.id, at: lastEntry.timestamp };
    turnEnds.push({ checkpoint, lastEntryIndex });
  }
  return turnEnds;
}

function turnStartIndices(branch: readonly PiEntry[], turnKeys: ReadonlySet<string>): Map<string, number> {
  const startIndexByKey = new Map<string, number>();
  for (const [index, entry] of branch.entries()) {
    const key = turnKeyStartedBy(entry);
    if (turnKeys.has(key) && !startIndexByKey.has(key)) startIndexByKey.set(key, index);
  }
  return startIndexByKey;
}

/** A terminal Pi writes no turn marker: its turn's key is the id of the turn's first entry. */
function turnKeyStartedBy(entry: PiEntry): string {
  const isTurnMarker = entry.type === "custom" && entry.customType === TURN_MARKER_TYPE;
  const markedTurn = isTurnMarker && isPlainObject(entry.data) ? entry.data.turn : undefined;
  return typeof markedTurn === "string" ? markedTurn : entry.id;
}

async function activeBranchOf(sessions: Sessions, id: SessionId): Promise<PiEntry[]> {
  const session = await sessions.sessionOnDisk(id);
  const { entries } = await sessions.sessionFiles.read(session.file);
  return activeBranch(entries);
}
