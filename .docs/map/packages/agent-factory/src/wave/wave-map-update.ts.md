# `packages/agent-factory/src/wave/wave-map-update.ts`

The map update of a wave in review: scouts bring the notes and overviews its own change made stale up to date. Started…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](../task/map-gaps.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isMapUpdateScout`](#interface-isMapUpdateScout) | function | ×2 | ×2 | Whether a scout belongs to a wave's map update, which answers nobody's question. | `packages/agent-factory/src/wave/wave-map-update.ts:42-44` |
| [`updateWaveMap`](#interface-updateWaveMap) | function | ×1 | ×1 | Sends the scouts that update the stale pages of the wave's own change; none while an update for the same tip runs. | `packages/agent-factory/src/wave/wave-map-update.ts:47-63` |

<a id="interface-isMapUpdateScout"></a>

**`isMapUpdateScout`** · `packages/agent-factory/src/wave/wave-map-update.ts:42-44` · function · ×2 files · ×2 uses

```ts
export function isMapUpdateScout({ caller, concern }: Pick<ScoutDeclaration, "caller" | "concern">): boolean
```

Whether a scout belongs to a wave's map update, which answers nobody's question.

<a id="interface-updateWaveMap"></a>

**`updateWaveMap`** · `packages/agent-factory/src/wave/wave-map-update.ts:47-63` · function · ×1 files · ×1 uses

```ts
export async function updateWaveMap(fold: WaveFold, upstreams: readonly WaveUpstream[], log: (text: string) => void, env?: RunnerEnv): Promise<void>
```

Sends the scouts that update the stale pages of the wave's own change; none while an update for the same tip runs.
