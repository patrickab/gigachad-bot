# `packages/agent-factory/src/wave/wave-sync.ts`

What waves hand in for the syncs of their central branches (`central-worktree/sync.ts`; contracts target-sync and…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RecentWaves`](#interface-RecentWaves) | type | ×2 | ×2 | The recent waves of a repository, read once per sync run. | `packages/agent-factory/src/wave/wave-sync.ts:30` |
| [`SyncedTips`](#interface-SyncedTips) | interface | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-sync.ts:149-153` |
| [`conflictLabel`](#interface-conflictLabel) | function | ×1 | ×1 | What a conflict's request calls the branch its commit is of. | `packages/agent-factory/src/wave/wave-sync.ts:136-141` |
| [`mergeSources`](#interface-mergeSources) | function | ×1 | ×1 | Merges what the wave's branch lacks of its sources into it, also while its review has begun; nothing without sources.… | `packages/agent-factory/src/wave/wave-sync.ts:65-71` |
| [`syncSources`](#interface-syncSources) | function | ×1 | ×1 | The look of the building wave's own runner at its sources: merges them, and the code its carried minors tasks wait for,… | `packages/agent-factory/src/wave/wave-sync.ts:78-86` |
| [`syncedTips`](#interface-syncedTips) | function | ×1 | ×1 | What the sync runs that concern the wave depend on: the tips of `repositoryTarget` and of its central branch. | `packages/agent-factory/src/wave/wave-sync.ts:156-160` |
| [`syncedWaves`](#interface-syncedWaves) | constant | ×1 | ×1 | The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits. | `packages/agent-factory/src/wave/wave-sync.ts:35-53` |
| [`SourceSync`](#interface-SourceSync) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-sync.ts:55-59` |

<a id="interface-RecentWaves"></a>

**`RecentWaves`** · `packages/agent-factory/src/wave/wave-sync.ts:30` · type · ×2 files · ×2 uses

```ts
export type RecentWaves
```

The recent waves of a repository, read once per sync run.

<a id="interface-SyncedTips"></a>

**`SyncedTips`** · `packages/agent-factory/src/wave/wave-sync.ts:149-153` · interface · ×1 files · ×1 uses

```ts
export interface SyncedTips
```

<a id="interface-conflictLabel"></a>

**`conflictLabel`** · `packages/agent-factory/src/wave/wave-sync.ts:136-141` · function · ×1 files · ×1 uses

```ts
export function conflictLabel({ id: waveId, target, sources }: CentralBranch, { from }: SyncConflict): string
```

What a conflict's request calls the branch its commit is of.

<a id="interface-mergeSources"></a>

**`mergeSources`** · `packages/agent-factory/src/wave/wave-sync.ts:65-71` · function · ×1 files · ×1 uses

```ts
export async function mergeSources(fold: WaveFold, upstreams: readonly WaveUpstream[], { withTarget }: { withTarget: boolean }): Promise<SourceSync>
```

Merges what the wave's branch lacks of its sources into it, also while its review has begun; nothing without sources.
Throws when the branch cannot move. `withTarget`: the target's tip too, as it is; that it conflicts is left to the caller.

<a id="interface-syncSources"></a>

**`syncSources`** · `packages/agent-factory/src/wave/wave-sync.ts:78-86` · function · ×1 files · ×1 uses

```ts
export async function syncSources(fold: WaveFold, upstreams: readonly WaveUpstream[], env: RunnerEnv): Promise<boolean>
```

The look of the building wave's own runner at its sources: merges them, and the code its carried minors tasks wait for,
and makes a new conflict a task of the wave; answers whether it did. Throws `ProtectedConflictError` for a conflict no
task may resolve.

<a id="interface-syncedTips"></a>

**`syncedTips`** · `packages/agent-factory/src/wave/wave-sync.ts:156-160` · function · ×1 files · ×1 uses

```ts
export async function syncedTips(fold: WaveFold, repositoryTarget: string): Promise<SyncedTips>
```

What the sync runs that concern the wave depend on: the tips of `repositoryTarget` and of its central branch.

<a id="interface-syncedWaves"></a>

**`syncedWaves`** · `packages/agent-factory/src/wave/wave-sync.ts:35-53` · constant · ×1 files · ×1 uses

```ts
export const syncedWaves
```

The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits.

<a id="interface-SourceSync"></a>

**`SourceSync`** · `packages/agent-factory/src/wave/wave-sync.ts:55-59` · interface · ×0 files · ×0 uses

```ts
export interface SourceSync
```
