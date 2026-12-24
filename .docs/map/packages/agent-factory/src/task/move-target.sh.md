# `packages/agent-factory/src/task/move-target.sh`

Shell step that moves a target branch to a finished commit without losing uncommitted work in its checkout.

The merge step runs this under its merge lock as the one irreversible act of a landing. Where the branch is checked out it fast-forwards that checkout and carries the user's uncommitted changes over; where it is not, it only swaps the branch's ref.

Consumes:
- Seven positional arguments from the merge step, among them the two exit codes it must answer with
- The merge lock, held by the caller around the whole script

Provides:
- On success the commit before and `primary`, `checkout` or `ref`, which tells the caller whether after-merge hooks apply
- Distinct exit codes for a target that moved meanwhile and for a checkout whose uncommitted changes conflict
- On such a conflict the colliding paths on stdout, NUL-separated, and a readable reason on stderr

Invariants:
- After either of the two special exit codes the branch is where it was, and the checkout holds its uncommitted changes as before; a git command that fails after the fast-forward ends the script without that guarantee
- The branch moves to exactly the commit id given; the name given beside it only labels the reflog, since a branch of that name may hold newer, ungated commits
- Git's own output goes to stderr, because the caller parses stdout

Facts:
- Git exits 0 when an autostash does not apply back, leaving markers and the stash: unmerged paths are therefore looked for after the fast-forward
- The two special exit codes are defined in merge.ts and passed in, so there is one copy
- The commit the caller read as the branch's tip is compared only when the branch is checked out nowhere; elsewhere the fast-forward is the guard
- The first worktree git lists is taken as the primary checkout

## Directory

- [`packages/agent-factory/src/task/`](../task.md)
