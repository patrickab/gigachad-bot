# `packages/agent-factory/src/task/landing-commit.ts`

Builds the commit a landing puts on the target branch, with the module map and changelog rendered into it.

A landing is the merge of finished work into its target. The commit is either a merge commit or the branch's one commit with the rendered pages folded in.

Consumes:
- The repo-map renderer and the changelog of memory-store
- The gated head and the target commit it holds

Provides:
- Merge commits for branch and conflict-task landings, the rendered tree, a replacement of one commit with that tree, and the branch following it after it landed

Invariants:
- A render changes only rendered map pages under `.docs` and `CHANGELOG.md`, so no gate runs again
- `onto` is the target tip the gated head holds, never the current one, so a target that moved during the gates fails the move

Facts:
- A failed map or changelog render does not stop the other or the landing; its reason is returned
- A merge commit is made even when no file differs: who builds on the branch waits for a target that holds it
- Folding a render throws when uncommitted changes in the checkout are in its way
- A branch that moved meanwhile does not follow its landed render; this is only logged
- A changelog the factory did not start is not written to

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MergeLanding`](#interface-MergeLanding) | interface | ×3 | ×3 | How a branch lands as a merge commit. | `packages/agent-factory/src/task/landing-commit.ts:24-29` |
| [`ChangelogEntry`](#interface-ChangelogEntry) | type | ×2 | ×2 | A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. | `packages/agent-factory/src/task/landing-commit.ts:21` |
| [`conflictLandingCommit`](#interface-conflictLandingCommit) | function | ×1 | ×1 | `head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,… | `packages/agent-factory/src/task/landing-commit.ts:54-57` |
| [`foldRender`](#interface-foldRender) | function | ×1 | ×1 | A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.… | `packages/agent-factory/src/task/landing-commit.ts:76-84` |
| [`followRender`](#interface-followRender) | function | ×1 | ×1 | Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile. | `packages/agent-factory/src/task/landing-commit.ts:130-137` |
| [`mergeLandingCommit`](#interface-mergeLandingCommit) | function | ×1 | ×1 | The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the… | `packages/agent-factory/src/task/landing-commit.ts:43-48` |
| [`ownSubjects`](#interface-ownSubjects) | function | ×1 | ×1 | The subjects of a branch's own commits: `onto..head` oldest first, without merges. | `packages/agent-factory/src/task/landing-commit.ts:32-35` |
| [`renderLanding`](#interface-renderLanding) | function | ×1 | ×1 | The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why. | `packages/agent-factory/src/task/landing-commit.ts:113-127` |

<a id="interface-MergeLanding"></a>

**`MergeLanding`** · `packages/agent-factory/src/task/landing-commit.ts:24-29` · interface · ×3 files · ×3 uses

```ts
export interface MergeLanding
```

How a branch lands as a merge commit.

<a id="interface-ChangelogEntry"></a>

**`ChangelogEntry`** · `packages/agent-factory/src/task/landing-commit.ts:21` · type · ×2 files · ×2 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit.

<a id="interface-conflictLandingCommit"></a>

**`conflictLandingCommit`** · `packages/agent-factory/src/task/landing-commit.ts:54-57` · function · ×1 files · ×1 uses

```ts
export async function conflictLandingCommit(exec: Exec, root: string, { head, onto }: { head: string; onto: string }, mergesIn: string, message: string): Promise<string>
```

`head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,
also when no file differs; `head` itself when `onto` holds it already.

<a id="interface-foldRender"></a>

**`foldRender`** · `packages/agent-factory/src/task/landing-commit.ts:76-84` · function · ×1 files · ×1 uses

```ts
export async function foldRender(exec: Exec, root: string, head: string, tree: string): Promise<string>
```

A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.
Throws when the uncommitted changes of `root` are in the way of checking it out.

<a id="interface-followRender"></a>

**`followRender`** · `packages/agent-factory/src/task/landing-commit.ts:130-137` · function · ×1 files · ×1 uses

```ts
export async function followRender(cleanup: Exec, root: string, head: string, rendered: string): Promise<void>
```

Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile.

<a id="interface-mergeLandingCommit"></a>

**`mergeLandingCommit`** · `packages/agent-factory/src/task/landing-commit.ts:43-48` · function · ×1 files · ×1 uses

```ts
export async function mergeLandingCommit(exec: Exec, root: string, { head, onto, tree }: { head: string; onto: string; tree: string }, landing: MergeLanding): Promise<string>
```

The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the
parents [`onto`, `head`], `onto` alone when that is `head` too. Made also when no file
differs: whoever builds on the branch waits for a target that holds this commit. `onto` is the target's tip that `head` holds, never its tip of now: a
target that moved during the gates fails the move.

<a id="interface-ownSubjects"></a>

**`ownSubjects`** · `packages/agent-factory/src/task/landing-commit.ts:32-35` · function · ×1 files · ×1 uses

```ts
export async function ownSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects of a branch's own commits: `onto..head` oldest first, without merges.

<a id="interface-renderLanding"></a>

**`renderLanding`** · `packages/agent-factory/src/task/landing-commit.ts:113-127` · function · ×1 files · ×1 uses

```ts
export async function renderLanding(exec: Exec, root: string, head: string, render: LandingRender): Promise<{ tree: string; failures: string[] }>
```

The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why.
