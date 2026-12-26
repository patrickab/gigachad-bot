# `packages/agent-factory/src/task/upstream.ts`

A target branch and its upstream, which other hosts land on too: first come, first served.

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
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](land-hook.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](upstream-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`bringUpstreamIn`](#interface-bringUpstreamIn) | function | ×2 | ×2 | Fetches the upstream of `branch` and brings it into the local branch. Without an upstream or with `push: false` it does… | `packages/agent-factory/src/task/upstream.ts:87-113` |
| [`gatesOnMerge`](#interface-gatesOnMerge) | function | ×2 | ×2 | The check that runs `gates` on the merge, in a borrowed folder; the merge they refused last is refused again without a… | `packages/agent-factory/src/task/upstream.ts:55-81` |
| [`refreshTarget`](#interface-refreshTarget) | function | ×2 | ×2 | `MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes… | `packages/agent-factory/src/task/upstream.ts:126-131` |
| [`Upstream`](#interface-Upstream) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/upstream.ts:27-33` |
| [`upstreamOf`](#interface-upstreamOf) | function | ×1 | ×2 | The upstream of `branch` in `repo`, null when it tracks none. | `packages/agent-factory/src/task/upstream.ts:36-40` |
| [`BroughtIn`](#interface-BroughtIn) | interface | ×0 | ×0 | Where the local branch stands afterwards. | `packages/agent-factory/src/task/upstream.ts:43-49` |
| [`MergeCheck`](#interface-MergeCheck) | type | ×0 | ×0 | Judges `commit`, the merge of a branch with its upstream's `theirs`: why the branch must not move to it, else null. | `packages/agent-factory/src/task/upstream.ts:52` |

<a id="interface-bringUpstreamIn"></a>

**`bringUpstreamIn`** · `packages/agent-factory/src/task/upstream.ts:87-113` · function · ×2 files · ×2 uses

```ts
export async function bringUpstreamIn(repo: string, branch: string, config: FactoryConfig, check: MergeCheck): Promise<BroughtIn>
```

Fetches the upstream of `branch` and brings it into the local branch. Without an upstream or with `push: false` it does nothing.
`check` judges a merge of both sides before the branch moves to it: the problem it answers leaves the branch as it was.

<a id="interface-gatesOnMerge"></a>

**`gatesOnMerge`** · `packages/agent-factory/src/task/upstream.ts:55-81` · function · ×2 files · ×2 uses

```ts
export function gatesOnMerge(repo: string, config: FactoryConfig, gates: string[][] = blockingGates(config)): MergeCheck
```

The check that runs `gates` on the merge, in a borrowed folder; the merge they refused last is refused again without a run.

<a id="interface-refreshTarget"></a>

**`refreshTarget`** · `packages/agent-factory/src/task/upstream.ts:126-131` · function · ×2 files · ×2 uses

```ts
export function refreshTarget(repo: string, branch: string, config: FactoryConfig, log: (text: string) => void = console.error): () => Promise<void>
```

`MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes on
with the local branch.

<a id="interface-Upstream"></a>

**`Upstream`** · `packages/agent-factory/src/task/upstream.ts:27-33` · interface · ×1 files · ×1 uses

```ts
export interface Upstream
```

<a id="interface-upstreamOf"></a>

**`upstreamOf`** · `packages/agent-factory/src/task/upstream.ts:36-40` · function · ×1 files · ×2 uses

```ts
export async function upstreamOf(repo: string, branch: string): Promise<Upstream | null>
```

The upstream of `branch` in `repo`, null when it tracks none.

<a id="interface-BroughtIn"></a>

**`BroughtIn`** · `packages/agent-factory/src/task/upstream.ts:43-49` · interface · ×0 files · ×0 uses

```ts
export interface BroughtIn
```

Where the local branch stands afterwards.

<a id="interface-MergeCheck"></a>

**`MergeCheck`** · `packages/agent-factory/src/task/upstream.ts:52` · type · ×0 files · ×0 uses

```ts
export type MergeCheck
```

Judges `commit`, the merge of a branch with its upstream's `theirs`: why the branch must not move to it, else null.
