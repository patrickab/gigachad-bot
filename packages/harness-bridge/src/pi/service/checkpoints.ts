// Operation group of `checkpoints`, `rewind` and `removeTurn` (capability `checkpoints`, contract `pi-session-tree`).
// - Checkpoints are a pure function of the session file's active branch: one per ended turn, oldest first, nothing
//   stored. The turn this service runs for the session has none; a turn without an end that no process runs counts
//   as ended (failed), as `awaitTurn` reads it, so a terminal Pi's turn in progress gets one too
// - A turn's last entry: the branch entry right before the entry that starts the next turn (its turn marker, or the
//   user message opening a terminal turn), the branch's leaf for the last turn. So entries between two turns
//   (a `model_change`, an idle injection, an earlier rewind record) end the earlier turn and stay with it on a rewind,
//   and a checkpoint's `at` is that entry's `timestamp` (non-decreasing, as Pi appends)
// - Read from the file, never from a live conversation: only the file carries entry ids, which a cut needs
// - `resolveCheckpointCut` is the one resolution of a `CheckpointId` to its cut, shared by rewind and fork
// - Rewind and removeTurn move the leaf only (conversation only, no workspace file touched, no line of the file
//   removed): the engine extension's `REWIND_COMMAND` runs `navigateTree` in the session's Pi process and appends
//   the rewind record, through `Sessions.writeThroughPi`; the move is confirmed from the file before answering, and
//   `session.updated` announces the summary of the rewound branch. A removal cuts right before the turn's start
// - `pi-bare` restores no files (no `fileRestore`): `restoreFiles` true or omitted rejects `unsupported` before
//   anything else; a dry run answers whatever it says. A running turn rejects `conflict` / `running`
// - Trap: `navigateTree` cannot leave the leaf on a `user` or `custom_message` entry it targets (it stops at the
//   parent), so such a cut end is reached by targeting the entry after it. When that entry is neither (an idle
//   injection ending a turn, followed by the next turn's marker), the injection cannot stay and the leaf ends on
//   its parent
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `CHECKPOINT_METHODS`. Ids are `../ids.ts`'s.
// The rewound conversation reaches a running Pi process's kept one through `liveSession.ts` (it reads the file anew
// at the rewind record) and the session summary through `catalogue.ts` (it follows the active branch).
import { readFile } from "node:fs/promises";

import { EngineError, type Checkpoint, type CheckpointId, type SessionId, type TurnId } from "harness-bridge";

import { decodeCheckpointId, decodeTurnId, encodeCheckpointId } from "../ids";
import { REWIND_COMMAND, REWIND_RECORD_TYPE, type RewindCommandInput } from "../piExtension";
import { activeBranch, parseSessionFile, type PiEntry } from "../sessionFile";
import { readConversation, TURN_MARKER_TYPE } from "../transcriptItems";
import type { Sessions } from "./sessions";
import type { OperationGroup } from "./sessionMethods";

/** The service methods of the `Engine` operations of the same name. */
export const CHECKPOINT_METHODS = {
  checkpoints: "checkpoints.list",
  rewind: "checkpoints.rewind",
  removeTurn: "checkpoints.removeTurn",
} as const;

export type CheckpointsInput = { id: SessionId };

export type RewindInput = { id: SessionId; checkpoint: CheckpointId; restoreFiles?: boolean };

export type RemoveTurnInput = { id: SessionId; turn: TurnId; dryRun?: boolean; restoreFiles?: boolean };

/** Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut. */
export type CheckpointCut = {
  checkpoint: Checkpoint;
  /** Root first; its last entry is the last entry of the checkpoint's turn. */
  conversation: PiEntry[];
};

/** A checkpoint with the index of its turn's last entry on the active branch. */
type TurnEnd = { checkpoint: Checkpoint; lastEntryIndex: number };

/** How many entries of the active branch `branch` a rewind keeps; rejects what the rewind's target rejects. */
type KeptLengthOf = (branch: readonly PiEntry[]) => number;

/** Where `navigateTree` goes (`target`) so that the leaf ends on `leafId` (`null`: no entry). */
type LeafMove = { target: string; leafId: string | null };

const checkpoints: OperationGroup = {
  capabilities: ["checkpoints"],
  methods: Object.values(CHECKPOINT_METHODS),
  register: ({ service, sessions }) => {
    service.registerMethod(CHECKPOINT_METHODS.checkpoints, async (input: CheckpointsInput): Promise<Checkpoint[]> => {
      const branch = await activeBranchOf(sessions, input.id);
      return checkpointsOf(input.id, branch, sessions.runningTurnOf(input.id)?.key);
    });
    service.registerMethod(CHECKPOINT_METHODS.rewind, (input: RewindInput) => rewind(sessions, input));
    service.registerMethod(CHECKPOINT_METHODS.removeTurn, (input: RemoveTurnInput) => removeTurn(sessions, input));
  },
};

export default checkpoints;

async function rewind(sessions: Sessions, { id, checkpoint, restoreFiles }: RewindInput): Promise<void> {
  requireConversationOnly(restoreFiles);
  const keptLengthOf: KeptLengthOf = (branch) => cutOfCheckpoint(id, branch, checkpoint).conversation.length;
  await rewindBranch(sessions, id, keptLengthOf);
}

/** Answers the turns that go: `turn` and every later one of the active branch, oldest first. */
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

/** `pi-bare` restores no files: only a conversation-only rewind (`restoreFiles: false`) is possible. */
function requireConversationOnly(restoreFiles: boolean | undefined): void {
  if (restoreFiles === false) return;
  const message = "pi-bare restores no workspace files: rewind and removeTurn need restoreFiles: false";
  throw new EngineError("unsupported", message, "fileRestore");
}

function requireIdle(sessions: Sessions, id: SessionId): void {
  if (sessions.runningTurnOf(id) === undefined) return;
  throw new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
}

/**
 * Cuts the session's active branch to its first `keptLengthOf(branch)` entries by moving the leaf in its Pi process.
 * The target is checked before the Pi process starts and again under the writer lock, on the file as it reads then.
 */
async function rewindBranch(sessions: Sessions, id: SessionId, keptLengthOf: KeptLengthOf): Promise<void> {
  requireIdle(sessions, id);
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
    await requireLeafMoved(live.file, command.request, move.leafId);
  });
  await sessions.announceSession(id);
}

/** The move that leaves the leaf on `branch[keptLength - 1]`; `keptLength` is below the branch's length. */
function leafMoveOf(branch: readonly PiEntry[], keptLength: number): LeafMove {
  const leaf = branch[keptLength - 1];
  const next = branch[keptLength]!;
  if (leaf !== undefined && !isLeftAtParent(leaf)) return { target: leaf.id, leafId: leaf.id };
  if (isLeftAtParent(next)) return { target: next.id, leafId: leaf?.id ?? null };
  if (leaf !== undefined) return { target: leaf.id, leafId: leaf.parentId };
  throw new EngineError(
    "unavailable",
    `No move of Pi's tree leaves the session without entries: its first entry is a ${next.type}`,
  );
}

/** Whether `navigateTree` to `entry` leaves the leaf at its parent instead of on it. */
function isLeftAtParent(entry: PiEntry): boolean {
  const isUserMessage = entry.type === "message" && entry.message.role === "user";
  return isUserMessage || entry.type === "custom_message";
}

/** Rejects unless the file's leaf is the rewind record of `request`, appended right after `leafId`. */
async function requireLeafMoved(file: string, request: string, leafId: string | null): Promise<void> {
  const { entries } = parseSessionFile(await readFile(file));
  const leaf = entries.at(-1);
  const isRewindRecord =
    leaf?.type === "custom" &&
    leaf.customType === REWIND_RECORD_TYPE &&
    isRecord(leaf.data) &&
    leaf.data.request === request;
  if (isRewindRecord && leaf.parentId === leafId) return;
  throw new EngineError("unavailable", `Pi did not move the leaf of session file ${file} to entry ${leafId}`);
}

/** The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`. */
export async function resolveCheckpointCut(
  sessions: Sessions,
  id: SessionId,
  checkpoint: CheckpointId,
): Promise<CheckpointCut> {
  const branch = await activeBranchOf(sessions, id);
  return cutOfCheckpoint(id, branch, checkpoint, sessions.runningTurnOf(id)?.key);
}

/** The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none. */
export function checkpointsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey?: string): Checkpoint[] {
  return turnEndsOf(session, branch, runningTurnKey).map((turnEnd) => turnEnd.checkpoint);
}

/**
 * The cut of `checkpoint` on the session's active branch `branch`. Rejects `not_found` for an id these functions did
 * not make, another session's checkpoint, and a turn that is not an ended turn of the branch.
 */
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

/** The branch index of the entry that starts each turn of `turnKeys`: its first turn marker, else its user message. */
function turnStartIndices(branch: readonly PiEntry[], turnKeys: ReadonlySet<string>): Map<string, number> {
  const startIndexByKey = new Map<string, number>();
  for (const [index, entry] of branch.entries()) {
    const key = turnKeyStartedBy(entry);
    if (turnKeys.has(key) && !startIndexByKey.has(key)) startIndexByKey.set(key, index);
  }
  return startIndexByKey;
}

/** The key of the turn `entry` would start: a marker's turn, else the entry's own id (a terminal Pi's turn key). */
function turnKeyStartedBy(entry: PiEntry): string {
  const isTurnMarker = entry.type === "custom" && entry.customType === TURN_MARKER_TYPE;
  const markedTurn = isTurnMarker && isRecord(entry.data) ? entry.data.turn : undefined;
  return typeof markedTurn === "string" ? markedTurn : entry.id;
}

async function activeBranchOf(sessions: Sessions, id: SessionId): Promise<PiEntry[]> {
  const session = await sessions.sessionOnDisk(id);
  const { entries } = parseSessionFile(await readFile(session.file));
  return activeBranch(entries);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
