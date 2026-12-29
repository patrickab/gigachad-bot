# `packages/merge-queue/src/move-target.sh`

Shell script that fast-forwards a branch to a commit and takes a checkout of it along, keeping uncommitted changes.

It runs under the repository's merge lock. A branch checked out somewhere is moved by a fast-forward merge in that folder, else by a compare-and-swap of the ref.

Consumes:
- Positional arguments from `move.ts`, including the exit codes for a moved branch and for colliding changes

Provides:
- On success the previous commit and whether the branch is checked out in the primary checkout, a worktree or nowhere
- Distinct exit codes: branch moved past the new commit, uncommitted changes conflict (paths NUL-separated on stdout), commit not descending from the read tip (3)

Invariants:
- On conflicting uncommitted changes the checkout is reset to its old commit and the changes are restored before it exits

Facts:
- A conflicting `--autostash` still exits 0, so unmerged files are looked for after the merge
- If that restore fails, the changes stay in git's stash and the message says so
- The caller's read tip ($5) is compared only when the branch is checked out nowhere; with a checkout, any tip that is an ancestor of the new commit is fast-forwarded
- The primary checkout is the first entry of `git worktree list`

## Directory

- [`packages/merge-queue/src/`](../src.md)
