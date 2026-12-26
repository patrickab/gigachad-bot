# `packages/agent-factory/src/task/landing-commit.ts`

Builds the commit a landing puts on the target from the gated head: a branch's merge commit or its one commit, with the…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MergeLanding`](#interface-MergeLanding) | interface | ×3 | ×3 | How a branch lands as a merge commit. | `packages/agent-factory/src/task/landing-commit.ts:25-32` |
| [`ChangelogEntry`](#interface-ChangelogEntry) | type | ×2 | ×2 | A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. | `packages/agent-factory/src/task/landing-commit.ts:22` |
| [`conflictLandingCommit`](#interface-conflictLandingCommit) | function | ×1 | ×1 | `head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,… | `packages/agent-factory/src/task/landing-commit.ts:67-70` |
| [`foldRender`](#interface-foldRender) | function | ×1 | ×1 | A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.… | `packages/agent-factory/src/task/landing-commit.ts:89-97` |
| [`followRender`](#interface-followRender) | function | ×1 | ×1 | Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile. | `packages/agent-factory/src/task/landing-commit.ts:143-150` |
| [`mergeLandingCommit`](#interface-mergeLandingCommit) | function | ×1 | ×1 | The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the… | `packages/agent-factory/src/task/landing-commit.ts:55-61` |
| [`ownSubjects`](#interface-ownSubjects) | function | ×1 | ×1 | The subjects of a branch's own commits: `onto..head` oldest first, without merges and stack commits of an earlier… | `packages/agent-factory/src/task/landing-commit.ts:35-38` |
| [`renderLanding`](#interface-renderLanding) | function | ×1 | ×1 | The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why. | `packages/agent-factory/src/task/landing-commit.ts:126-140` |

<a id="interface-MergeLanding"></a>

**`MergeLanding`** · `packages/agent-factory/src/task/landing-commit.ts:25-32` · interface · ×3 files · ×3 uses

```ts
export interface MergeLanding
```

How a branch lands as a merge commit.

<a id="interface-ChangelogEntry"></a>

**`ChangelogEntry`** · `packages/agent-factory/src/task/landing-commit.ts:22` · type · ×2 files · ×2 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit.

<a id="interface-conflictLandingCommit"></a>

**`conflictLandingCommit`** · `packages/agent-factory/src/task/landing-commit.ts:67-70` · function · ×1 files · ×1 uses

```ts
export async function conflictLandingCommit(exec: Exec, root: string, { head, onto }: { head: string; onto: string }, mergesIn: string, message: string): Promise<string>
```

`head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,
also when no file differs; `head` itself when `onto` holds it already.

<a id="interface-foldRender"></a>

**`foldRender`** · `packages/agent-factory/src/task/landing-commit.ts:89-97` · function · ×1 files · ×1 uses

```ts
export async function foldRender(exec: Exec, root: string, head: string, tree: string): Promise<string>
```

A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.
Throws when the uncommitted changes of `root` are in the way of checking it out.

<a id="interface-followRender"></a>

**`followRender`** · `packages/agent-factory/src/task/landing-commit.ts:143-150` · function · ×1 files · ×1 uses

```ts
export async function followRender(cleanup: Exec, root: string, head: string, rendered: string): Promise<void>
```

Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile.

<a id="interface-mergeLandingCommit"></a>

**`mergeLandingCommit`** · `packages/agent-factory/src/task/landing-commit.ts:55-61` · function · ×1 files · ×1 uses

```ts
export async function mergeLandingCommit(exec: Exec, root: string, { head, onto, tree }: { head: string; onto: string; tree: string }, landing: MergeLanding): Promise<string>
```

The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the
parents [`onto`, the branch's last commit], `onto` alone when that is the last commit too. Made also when no file
differs: whoever builds on the branch waits for a target that holds this commit. `onto` is the target's tip that `head` holds, never its tip of now: a
target that moved during the gates fails the move.

<a id="interface-ownSubjects"></a>

**`ownSubjects`** · `packages/agent-factory/src/task/landing-commit.ts:35-38` · function · ×1 files · ×1 uses

```ts
export async function ownSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects of a branch's own commits: `onto..head` oldest first, without merges and stack commits of an earlier release.

<a id="interface-renderLanding"></a>

**`renderLanding`** · `packages/agent-factory/src/task/landing-commit.ts:126-140` · function · ×1 files · ×1 uses

```ts
export async function renderLanding(exec: Exec, root: string, head: string, render: LandingRender): Promise<{ tree: string; failures: string[] }>
```

The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why.
