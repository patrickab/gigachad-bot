# `packages/merge-queue/README.md`

Documents how merges into one branch take turns, share check runs and move it, and what the caller must supply.

Read it before changing either the package or a caller of it. It draws the line between the package and its caller, walks through one merge and lists the on-disk state shared with older releases.

Provides:
- The split of ownership between package and caller
- The steps of one merge, its retries and the rules of batches
- Names and shapes of the lock, queue and batch verdict files under the git common dir

Invariants:
- The files and field names it lists stay as they are while older factory releases work in the same repository; new fields are only optional ones

## Directory

- [`packages/merge-queue/`](../merge-queue.md)
