# `packages/merge-queue/src`

?

## Parent

- [`packages/merge-queue/`](../merge-queue.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`batch.ts`](src/batch.ts.md)             | Lets queued merges share one check run: the next in line are tested as one stack and each still lands in its own turn.… |
| [`commands.ts`](src/commands.ts.md)       | The shape of the command runner a caller hands to the merge queue, and the git call made through it. |
| [`index.ts`](src/index.ts.md)             | Lands work on a branch of a git repository, through a merge queue with shared check runs or by moving it directly. |
| [`move-target.sh`](src/move-target.sh.md) | Fast-forwards a branch to a commit, taking a checkout of it along with its uncommitted changes. Arguments: $1 primary… |
| [`move.ts`](src/move.ts.md)               | Moves a branch or a checkout's HEAD commit under the repository's merge lock, without a turn in any queue. |
| [`queue.ts`](src/queue.ts.md)             | Merges a branch into its target: waits for its turn in the target's queue, then prepares, checks, seals and lands it.… |
