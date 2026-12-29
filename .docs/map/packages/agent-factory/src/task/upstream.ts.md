# `packages/agent-factory/src/task/upstream.ts`

Keeps a target branch in step with its remote upstream, which other hosts land work on too.

Whoever lands first wins: the local branch is moved to what the upstream holds, and local commits the upstream lacks are kept by merging both sides.

Consumes:
- The branch's git upstream and the `push` setting
- Gates run in a borrowed folder, and the after-merge hooks

Provides:
- Fetching and bringing in the upstream, with where the branch then stands and any problem
- A check that gates a merge of both sides, and a fast-forward-only refresh for landings

Invariants:
- The branch moves to a merge of both sides only once the check passed; a conflict or a failing gate leaves it and needs a person
- The landing refresh never makes such a merge, else a landing would wait for gates twice; its problem is only logged

State:
- `factory-upstream-refused.json` in the git common dir holds the last merge whose gates failed

Facts:
- A refused merge (same tree and gates) is not tested again until a side changes or that file is deleted; a broken environment or a killed run records nothing
- Without an upstream, without a tracking ref or with `push: false` nothing happens
- After-merge hooks run when lockfiles changed and the branch is checked out in the primary checkout; an unfinished run is retried at the next call
- Without any required gate a merge is accepted unchecked

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](after-merge.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](land-hook.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](upstream-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`bringUpstreamIn`](#interface-bringUpstreamIn) | function | ×2 | ×2 | Fetches the upstream of `branch` and brings it into the local branch. Without an upstream or with `push: false` it does… | `packages/agent-factory/src/task/upstream.ts:99-125` |
| [`gatesOnMerge`](#interface-gatesOnMerge) | function | ×2 | ×2 | The check that runs the gates of `required` on the merge, in a borrowed folder: a change's measured against the… | `packages/agent-factory/src/task/upstream.ts:59-87` |
| [`refreshTarget`](#interface-refreshTarget) | function | ×2 | ×2 | `MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes… | `packages/agent-factory/src/task/upstream.ts:138-143` |
| [`MergeCheck`](#interface-MergeCheck) | type | ×1 | ×2 | Judges `commit`, the merge of a branch with its upstream's `theirs`: why the branch must not move to it, else null. | `packages/agent-factory/src/task/upstream.ts:53` |
| [`Upstream`](#interface-Upstream) | interface | ×1 | ×4 |  | `packages/agent-factory/src/task/upstream.ts:28-34` |
| [`fetchUpstream`](#interface-fetchUpstream) | function | ×1 | ×1 | Moves the tracking ref to what the remote holds; why the remote cannot be reached, else null. | `packages/agent-factory/src/task/upstream.ts:90-93` |
| [`upstreamOf`](#interface-upstreamOf) | function | ×1 | ×2 | The upstream of `branch` in `repo`, null when it tracks none. | `packages/agent-factory/src/task/upstream.ts:37-41` |
| [`BroughtIn`](#interface-BroughtIn) | interface | ×0 | ×0 | Where the local branch stands afterwards. | `packages/agent-factory/src/task/upstream.ts:44-50` |

<a id="interface-bringUpstreamIn"></a>

**`bringUpstreamIn`** · `packages/agent-factory/src/task/upstream.ts:99-125` · function · ×2 files · ×2 uses

```ts
export async function bringUpstreamIn(repo: string, branch: string, config: FactoryConfig, check: MergeCheck): Promise<BroughtIn>
```

Fetches the upstream of `branch` and brings it into the local branch. Without an upstream or with `push: false` it does nothing.
`check` judges a merge of both sides before the branch moves to it: the problem it answers leaves the branch as it was.

<a id="interface-gatesOnMerge"></a>

**`gatesOnMerge`** · `packages/agent-factory/src/task/upstream.ts:59-87` · function · ×2 files · ×2 uses

```ts
export function gatesOnMerge(repo: string, config: FactoryConfig, required: GateRequirement): MergeCheck
```

The check that runs the gates of `required` on the merge, in a borrowed folder: a change's measured against the upstream's
side, a full suite without a base. The merge they refused last is refused again without a run.

<a id="interface-refreshTarget"></a>

**`refreshTarget`** · `packages/agent-factory/src/task/upstream.ts:138-143` · function · ×2 files · ×2 uses

```ts
export function refreshTarget(repo: string, branch: string, config: FactoryConfig, log: (text: string) => void = console.error): () => Promise<void>
```

`MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes on
with the local branch.

<a id="interface-MergeCheck"></a>

**`MergeCheck`** · `packages/agent-factory/src/task/upstream.ts:53` · type · ×1 files · ×2 uses

```ts
export type MergeCheck
```

Judges `commit`, the merge of a branch with its upstream's `theirs`: why the branch must not move to it, else null.

<a id="interface-Upstream"></a>

**`Upstream`** · `packages/agent-factory/src/task/upstream.ts:28-34` · interface · ×1 files · ×4 uses

```ts
export interface Upstream
```

<a id="interface-fetchUpstream"></a>

**`fetchUpstream`** · `packages/agent-factory/src/task/upstream.ts:90-93` · function · ×1 files · ×1 uses

```ts
export async function fetchUpstream(repo: string, { remote, ref, trackingRef }: Upstream): Promise<string | null>
```

Moves the tracking ref to what the remote holds; why the remote cannot be reached, else null.

<a id="interface-upstreamOf"></a>

**`upstreamOf`** · `packages/agent-factory/src/task/upstream.ts:37-41` · function · ×1 files · ×2 uses

```ts
export async function upstreamOf(repo: string, branch: string): Promise<Upstream | null>
```

The upstream of `branch` in `repo`, null when it tracks none.

<a id="interface-BroughtIn"></a>

**`BroughtIn`** · `packages/agent-factory/src/task/upstream.ts:44-50` · interface · ×0 files · ×0 uses

```ts
export interface BroughtIn
```

Where the local branch stands afterwards.
