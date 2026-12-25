# `packages/agent-factory/src/task/landing-commit.ts`

Builds the commit a landing puts on the target from the gated head: the squash of a wave's commits, and the module map…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)

## Imported by

- [`packages/agent-factory/src/central/land.ts`](../central/land.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SquashLanding`](#interface-SquashLanding) | interface | ×3 | ×3 |  | `packages/agent-factory/src/task/landing-commit.ts:22-27` |
| [`ChangelogEntry`](#interface-ChangelogEntry) | type | ×2 | ×2 | A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. | `packages/agent-factory/src/task/landing-commit.ts:20` |
| [`followRender`](#interface-followRender) | function | ×1 | ×1 | Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile. | `packages/agent-factory/src/task/landing-commit.ts:134-141` |
| [`renderInto`](#interface-renderInto) | function | ×1 | ×1 | Renders the module map and the changelog of `head` (the HEAD of `root`) into a commit, not checked out; `head` itself… | `packages/agent-factory/src/task/landing-commit.ts:113-131` |
| [`squashCommit`](#interface-squashCommit) | function | ×1 | ×1 | The commit a squash lands for the gated `head` on `onto` (a `squashed-branch` landing of `merge.ts`): `ref` set to… | `packages/agent-factory/src/task/landing-commit.ts:40-54` |
| [`squashSubjects`](#interface-squashSubjects) | function | ×1 | ×1 | The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced… | `packages/agent-factory/src/task/landing-commit.ts:30-33` |

<a id="interface-SquashLanding"></a>

**`SquashLanding`** · `packages/agent-factory/src/task/landing-commit.ts:22-27` · interface · ×3 files · ×3 uses

```ts
export interface SquashLanding
```

<a id="interface-ChangelogEntry"></a>

**`ChangelogEntry`** · `packages/agent-factory/src/task/landing-commit.ts:20` · type · ×2 files · ×2 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit.

<a id="interface-followRender"></a>

**`followRender`** · `packages/agent-factory/src/task/landing-commit.ts:134-141` · function · ×1 files · ×1 uses

```ts
export async function followRender(cleanup: Exec, root: string, head: string, rendered: string): Promise<void>
```

Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile.

<a id="interface-renderInto"></a>

**`renderInto`** · `packages/agent-factory/src/task/landing-commit.ts:113-131` · function · ×1 files · ×1 uses

```ts
export async function renderInto(exec: Exec, root: string, head: string, render: LandingRender, keepCommits: boolean): Promise<{ commit: string; failures: string[] }>
```

Renders the module map and the changelog of `head` (the HEAD of `root`) into a commit, not checked out; `head` itself
when the render changes nothing. One that fails leaves the other: `failures` says why. Throws when the uncommitted
changes of `root` are in the way of checking the commit out.
- `keepCommits`: a child commit of `head`, since another repository may pin `head` itself
- else `head` folded: the rendered tree with `head`'s parents, author and message

<a id="interface-squashCommit"></a>

**`squashCommit`** · `packages/agent-factory/src/task/landing-commit.ts:40-54` · function · ×1 files · ×1 uses

```ts
export async function squashCommit(exec: Exec, root: string, head: string, onto: string, squash: SquashLanding): Promise<string>
```

The commit a squash lands for the gated `head` on `onto` (a `squashed-branch` landing of `merge.ts`): `ref` set to `head`, then
one commit of `head`'s tree on `onto`. `head` itself when it is one commit on `onto` or `onto` (then no ref is set).
Never on the target's tip of now: a target that moved during the gates fails the move.

<a id="interface-squashSubjects"></a>

**`squashSubjects`** · `packages/agent-factory/src/task/landing-commit.ts:30-33` · function · ×1 files · ×1 uses

```ts
export async function squashSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced head sits on one).
