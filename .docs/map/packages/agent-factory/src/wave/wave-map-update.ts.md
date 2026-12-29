# `packages/agent-factory/src/wave/wave-map-update.ts`

Sends scouts to bring the repository map up to date with what a wave under review changed.

The wave runner starts it as a background job beside the review. It finds the notes and overviews the wave's own change made stale and splits them among detached scouts (exploring agents that may write the map); it never changes the wave.

Consumes:
- The wave's own change: the central branch's tip and its base without what other waves brought
- The stale pages reported by task/map-gaps.ts, and which of them were written for other code than the base holds
- The scouts of agents/scouts.ts: sending, listing live ones, cancelling
- A scout's brief that holds whole each overview among its `writes`: the concern tells the scout not to read those with `map_read`

Provides:
- At most the scout limit less one scouts per update, about 25 pages each, all overviews in one share
- A concern that marks a page `(other code)` where the diff of the change does not settle it, and tells the scout to check that page's whole text against the source
- The concern asks the same whole check of an overview above that is not listed but already stands with stale reasons in the scout's brief
- The test whether a scout belongs to a map update

Invariants:
- A running update for the same tip is left alone; one for an older tip is cancelled before the stale pages are read
- A scout's `writes` must cover every overview in its share, since the concern points it to its brief for their text

Facts:
- A map update scout is told apart only by the first words of its concern, so that older releases can still read its record
- A scout that cannot be sent is logged and its pages stay stale
- The wave's stage is read before each scout and nothing more is sent once it is cancelled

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
