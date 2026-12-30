# `packages/agent-factory/src/task/landing-commit.ts`

Builds the commits a landing puts on the target branch, with the module map and changelog rendered into the topmost.

A landing is the merge of finished work into its target. What lands is a merge commit, a clean history (a commit per goal below a commit of the landing's own, showing none of the branch's commits) or the branch's one commit with the rendered pages folded in.

Consumes:
- The repo-map renderer and the changelog of memory-store
- The gated head and the target commit it holds

Provides:
- Merge commits for a plan's wave and for conflict tasks, and the goal and landing commits of a clean history
- A replace ref that gives a clean landing commit the branch's last commit as a further parent, so the factory's git takes the branch for merged
- The rendered tree, a replacement of one commit with that tree, and the branch following it after it landed

Invariants:
- A render changes only rendered map pages under `.docs` and `CHANGELOG.md`, so no gate runs again
- `onto` is the target tip the gated head holds, never the current one, so a target that moved during the gates fails the move

Facts:
- A goal commit's tree is the branch at that goal's last commit with the target tip merged in, the branch's lines winning a conflict; no gate runs on such a tree
- The replace ref is written when the commits are built, before the target moves; it stays after a landing that fails, harmless
- A failed map or changelog render does not stop the other or the landing; its reason is returned
- A merge or landing commit is made even when no file differs: who builds on the branch waits for a target that holds it
- Folding a render throws when uncommitted changes in the checkout are in its way
- A branch that moved meanwhile does not follow its landed render; this is only logged
- A changelog the factory did not start is not written to

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CleanLanding`](#interface-CleanLanding) | interface | ×3 | ×3 | How a branch lands with a clean history (contract landed-history): the target shows a commit per goal and the landing's… | `packages/agent-factory/src/task/landing-commit.ts:28-33` |
| [`ChangelogEntry`](#interface-ChangelogEntry) | type | ×2 | ×2 | A changelog entry of a landing; `goal`: the index of the `CleanLanding` goal whose commit it names, absent: the landing… | `packages/agent-factory/src/task/landing-commit.ts:25` |
| [`LandingGoal`](#interface-LandingGoal) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/landing-commit.ts:35-39` |
| [`cleanLandingCommits`](#interface-cleanLandingCommits) | function | ×1 | ×1 | The commits of a clean landing: a line of goal commits from `onto` up, above it the landing commit of `tree` (the gated… | `packages/agent-factory/src/task/landing-commit.ts:65-77` |
| [`conflictLandingCommit`](#interface-conflictLandingCommit) | function | ×1 | ×1 | `head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,… | `packages/agent-factory/src/task/landing-commit.ts:83-86` |
| [`foldRender`](#interface-foldRender) | function | ×1 | ×1 | A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.… | `packages/agent-factory/src/task/landing-commit.ts:105-113` |
| [`followRender`](#interface-followRender) | function | ×1 | ×1 | Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile. | `packages/agent-factory/src/task/landing-commit.ts:159-166` |
| [`mergeLandingCommit`](#interface-mergeLandingCommit) | function | ×1 | ×1 | The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the… | `packages/agent-factory/src/task/landing-commit.ts:53-56` |
| [`ownSubjects`](#interface-ownSubjects) | function | ×1 | ×1 | The subjects of a branch's own commits: `onto..head` oldest first, without merges. | `packages/agent-factory/src/task/landing-commit.ts:42-45` |
| [`renderLanding`](#interface-renderLanding) | function | ×1 | ×1 | The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why. | `packages/agent-factory/src/task/landing-commit.ts:142-156` |

<a id="interface-CleanLanding"></a>

**`CleanLanding`** · `packages/agent-factory/src/task/landing-commit.ts:28-33` · interface · ×3 files · ×3 uses

```ts
export interface CleanLanding
```

How a branch lands with a clean history (contract landed-history): the target shows a commit per goal and the landing's own.

<a id="interface-ChangelogEntry"></a>

**`ChangelogEntry`** · `packages/agent-factory/src/task/landing-commit.ts:25` · type · ×2 files · ×2 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `goal`: the index of the `CleanLanding` goal whose commit it names, absent: the landing commit.

<a id="interface-LandingGoal"></a>

**`LandingGoal`** · `packages/agent-factory/src/task/landing-commit.ts:35-39` · interface · ×1 files · ×1 uses

```ts
export interface LandingGoal
```

<a id="interface-cleanLandingCommits"></a>

**`cleanLandingCommits`** · `packages/agent-factory/src/task/landing-commit.ts:65-77` · function · ×1 files · ×1 uses

```ts
export async function cleanLandingCommits(exec: Exec, root: string, { head, onto, tree }: { head: string; onto: string; tree: string }, landing: CleanLanding): Promise<{ commit: string; goalCommits: string[] }>
```

The commits of a clean landing: a line of goal commits from `onto` up, above it the landing commit of `tree` (the gated
`head`'s, rendered) with the parents [`onto`, the last goal commit], `onto` alone without goals.
- A goal commit's tree is the branch at the goal's `lastCommit` with `onto` merged in, the branch's lines where both conflict
- The replace ref that gives the landing commit `head` as its last parent is written here, so before the target moves;
  for a landing that then fails it stays, harmless

<a id="interface-conflictLandingCommit"></a>

**`conflictLandingCommit`** · `packages/agent-factory/src/task/landing-commit.ts:83-86` · function · ×1 files · ×1 uses

```ts
export async function conflictLandingCommit(exec: Exec, root: string, { head, onto }: { head: string; onto: string }, mergesIn: string, message: string): Promise<string>
```

`head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,
also when no file differs; `head` itself when `onto` holds it already.

<a id="interface-foldRender"></a>

**`foldRender`** · `packages/agent-factory/src/task/landing-commit.ts:105-113` · function · ×1 files · ×1 uses

```ts
export async function foldRender(exec: Exec, root: string, head: string, tree: string): Promise<string>
```

A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.
Throws when the uncommitted changes of `root` are in the way of checking it out.

<a id="interface-followRender"></a>

**`followRender`** · `packages/agent-factory/src/task/landing-commit.ts:159-166` · function · ×1 files · ×1 uses

```ts
export async function followRender(cleanup: Exec, root: string, head: string, rendered: string): Promise<void>
```

Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile.

<a id="interface-mergeLandingCommit"></a>

**`mergeLandingCommit`** · `packages/agent-factory/src/task/landing-commit.ts:53-56` · function · ×1 files · ×1 uses

```ts
export async function mergeLandingCommit(exec: Exec, root: string, { head, onto, tree }: { head: string; onto: string; tree: string }, message: CommitMessage): Promise<string>
```

The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the
parents [`onto`, `head`], `onto` alone when that is `head` too. Made also when no file
differs: whoever builds on the branch waits for a target that holds this commit. `onto` is the target's tip that `head` holds, never its tip of now: a
target that moved during the gates fails the move.

<a id="interface-ownSubjects"></a>

**`ownSubjects`** · `packages/agent-factory/src/task/landing-commit.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function ownSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects of a branch's own commits: `onto..head` oldest first, without merges.

<a id="interface-renderLanding"></a>

**`renderLanding`** · `packages/agent-factory/src/task/landing-commit.ts:142-156` · function · ×1 files · ×1 uses

```ts
export async function renderLanding(exec: Exec, root: string, head: string, render: LandingRender): Promise<{ tree: string; failures: string[] }>
```

The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why.
