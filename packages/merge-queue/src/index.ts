/**
 * merge-queue: how work lands on a branch of a git repository.
 * - Provides: a merge in the queue of its target, checked alone or in a batch (`merge`), moving a branch by compare and
 *   swap under the repository's merge lock (`moveBranch`), replacing the HEAD commit of a checkout (`replaceHead`), and a caller's own move under that lock
 *   (`runUnderMergeLock`)
 * - Consumes: git, `flock`, `memory-store` (pid locks, slot pool) and the commands its caller runs for it (`Commands`);
 *   nothing of agents, tasks or the factory
 */
export type { Candidate, CheckRun, CheckSubject, Checks, Sharing } from "./batch.ts";
export type { CommandResult, Commands, Exec } from "./commands.ts";
export { merge, type Landed, type MergeRequest, type QueueResult } from "./queue.ts";
export { MERGE_ATTEMPTS, moveBranch, replaceHead, runUnderMergeLock, type BranchMove, type CheckedOutIn, type MoveResult } from "./move.ts";
