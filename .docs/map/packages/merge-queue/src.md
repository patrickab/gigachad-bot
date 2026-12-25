# `packages/merge-queue/src`

?

## Parent

- [`packages/merge-queue/`](../merge-queue.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`batch.ts`](src/batch.ts.md)             | Batches of the merge queue (`queue.ts`): the merge whose turn it is tests itself and the merges waiting behind it as… |
| [`commands.ts`](src/commands.ts.md)       | The commands the package runs through its caller, which decides how they are spawned and cancelled. The types are… |
| [`index.ts`](src/index.ts.md)             | merge-queue: how work lands on a branch of a git repository. |
| [`move-target.sh`](src/move-target.sh.md) | Moves a branch to a commit; `move.ts` (`moveBranch`) runs it under the merge lock. Arguments: $1 primary checkout, $2… |
| [`move.ts`](src/move.ts.md)               | Moves a branch by compare and swap under the repository's merge lock, without a turn in any queue. |
| [`queue.ts`](src/queue.ts.md)             | A merge in the queue of its target branch: waits for its turn, then prepares, checks (`batch.ts`), seals and moves the… |
