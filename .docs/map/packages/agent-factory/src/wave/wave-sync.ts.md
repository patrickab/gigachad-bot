# `packages/agent-factory/src/wave/wave-sync.ts`

What waves hand in for the syncs of their central branches (`central/sync.ts`; contract target-sync).

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RecentWaves`](#interface-RecentWaves) | type | ×2 | ×2 | The recent waves of a repository, read once per sync run. | `packages/agent-factory/src/wave/wave-sync.ts:21` |
| [`syncedState`](#interface-syncedState) | function | ×1 | ×1 | What a sync run started at `repositoryTarget` depends on for the wave, as one comparable text: the tips of that target… | `packages/agent-factory/src/wave/wave-sync.ts:50-54` |
| [`syncedWaves`](#interface-syncedWaves) | constant | ×1 | ×1 | The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits. | `packages/agent-factory/src/wave/wave-sync.ts:26-38` |

<a id="interface-RecentWaves"></a>

**`RecentWaves`** · `packages/agent-factory/src/wave/wave-sync.ts:21` · type · ×2 files · ×2 uses

```ts
export type RecentWaves
```

The recent waves of a repository, read once per sync run.

<a id="interface-syncedState"></a>

**`syncedState`** · `packages/agent-factory/src/wave/wave-sync.ts:50-54` · function · ×1 files · ×1 uses

```ts
export async function syncedState(fold: WaveFold, repositoryTarget: string): Promise<string>
```

What a sync run started at `repositoryTarget` depends on for the wave, as one comparable text: the tips of that
target and, while the wave takes syncs, of its central branch, which its tasks' merges move.

<a id="interface-syncedWaves"></a>

**`syncedWaves`** · `packages/agent-factory/src/wave/wave-sync.ts:26-38` · constant · ×1 files · ×1 uses

```ts
export const syncedWaves
```

The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits.
