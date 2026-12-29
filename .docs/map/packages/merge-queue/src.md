# `packages/merge-queue/src`

Lands a branch on a git target branch: merges take turns in a queue and can share one run of the checks.

Several merges into one branch would otherwise race to move it and each run the checks alone. The caller says what the checks are and what lands, and hands in the runner that executes commands; the agent factory's merge step is such a caller.

A merge enters through `queue.ts`, which waits for its turn in the target's queue, then prepares, checks, seals and lands it. `batch.ts` lets the next merges in line be tested as one stack, after which each still lands in its own turn. `move.ts` serves callers that need no turn: it moves a branch or a checkout's HEAD commit under the repository's merge lock.

## Boundaries

- The package spawns no commands itself: the caller's command runner does (commands.ts)
- Older factory releases read and write the queued merges and batch verdicts too: add only optional fields to them (batch.ts)

## Parent

- [`packages/merge-queue/`](../merge-queue.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`batch.ts`](src/batch.ts.md)             | Lets merges waiting in the queue share one check run by testing them as one stack. |
| [`commands.ts`](src/commands.ts.md)       | The shape of the command runner a caller hands to the merge queue, and the git call made through it. |
| [`index.ts`](src/index.ts.md)             | Public import of the merge queue: merging through the queue, moving a branch directly and their types. |
| [`move-target.sh`](src/move-target.sh.md) | Shell script that fast-forwards a branch to a commit and takes a checkout of it along, keeping uncommitted changes. |
| [`move.ts`](src/move.ts.md)               | Moves a branch or a checkout's HEAD under the repository's merge lock, without a turn in any queue. |
| [`queue.ts`](src/queue.ts.md)             | Runs one merge: waits its turn for the target branch, then prepares, checks, seals and lands it. |

## Entry points

- [`packages/merge-queue/src/index.ts`](src/index.ts.md) — Public API of merge-queue
