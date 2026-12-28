# merge-queue

How work lands on a branch of a git repository when several merges want to: they take turns, share check runs where they
can, and a merge that finds the branch moved starts over.

```mermaid
flowchart TB
  W[Merges waiting for one target] -- first come, first served --> P["prepare:<br/>bring the target in"]
  P --> K{Already proven, or<br/>passed in a batch?}
  K -- no --> C["Checks, on this merge or on<br/>a batch with those behind it"]
  K -- yes --> S["seal:<br/>the commit that lands"]
  C -- passed --> S
  C -- failed alone --> X[Ends, target unmoved]
  C -- batch failed --> C
  S --> M[Move the target under the lock]
  M -- a branch moved meanwhile --> P
  M -- moved --> L[landed]
  L -- turn is free --> W
  classDef caller stroke-dasharray: 5 5
  class P,C,S,L caller
```

Dashed: a callback, whose content is the caller's. Everything else is the package's.

`merge` is one merge in the queue of its target branch; `moveBranch` and `replaceHead` move a branch without a turn, and
`runUnderMergeLock` runs a caller's own move under the same lock. The
types in `src/` are the reference for signatures.

## Ownership

| The package owns | The caller owns |
| --- | --- |
| The order of merges per target branch | Preparing the branch: bringing the target in, judging it |
| The retries of one merge (`MERGE_ATTEMPTS`) | What the checks are and how they run |
| Batches: which waiting merges share a run | The commit that lands: rendering, squashing |
| When the checks run | Recording, hooks and everything else after the move |
| Moving a branch by compare and swap under the merge lock | |

It knows no agents, tasks or factory configuration. It depends on `memory-store` for pid locks, atomic writes and the slot
pool.

## One merge

1. Wait for the turn: one merge per target has it, first come first served; different targets never wait for each
   other. `whileWaiting` runs about every 2 s and may leave the queue, as `stop` or a killed wait do.
2. `prepare` answers the candidate to land.
3. The checks run, unless the candidate is proven or a batch verdict covers it.
4. `seal` answers the commit that lands.
5. `refreshTarget` may bring in what other hosts landed; then `beforeMove`, and the target moves and its checkout follows, uncommitted changes kept.
6. `landed` runs, still in the turn.

- A merged branch or a target that moved on the way starts over at 2, up to `MERGE_ATTEMPTS`; then the result is
  `branch_moved` or `target_moved`.
- Only a `landed` result moved the target. A rejection from the `landed` callback comes after the move.
  - Exception: a failed move whose checkout cannot be put back; its `output` names the checkout, the commit and where
    the uncommitted changes are.
- `skipsQueue` runs the steps at once, without a turn; only a merge without checks may.

## Batches

Without them, five waiting merges would need five check runs in a row.

- The merge with the turn stacks itself and the merges directly behind it with the same `Sharing.key` and runs the checks
  once on the stack, up to `Sharing.size`. A merge that cannot be stacked is left out.
- Only the verdict is shared. Each merge lands itself in its own turn, and skips its checks only when its files are those
  of the stack up to it, rendered and dropped files aside.
- After a failed batch every member tests alone. A cancelled run says nothing about the others.
- Every doubt means "test alone".

## State shared with older releases

Older factory releases work in the same repository at the same time, so these keep their names and shapes, all under the
git common dir. New fields are only added as optional ones.

| Path | Content |
| --- | --- |
| `factory-merge.lock` | `flock` file of every move |
| `factory-merge-pool/targets/<encodeURIComponent(target)>/` | The queue: a slot pool of size 1 (`1/hold`, `pool.lock`, `waiting/`) |
| `…/waiting/<pid>-<start>-<parent pid>-<uuid>` | `{"owner": {id, branch, gates, dropped}, "priority": false, "at"}`; `gates` is the sharing key or null |
| `…/batch.json` | `{gates, dropped, tested: {<branch>: <commit>}, failed: [<id>]}` |
