# `packages/agent-factory/src/wave/wave-table.ts`

A wave's table (contract agent-table): one row per agent of its look with its session figures, wall time, cost and its…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/wave-flow.ts`](../agents/wave-flow.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/scripts/backfill-wave-tables.ts`](../../scripts/backfill-wave-tables.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`computeWaveTable`](#interface-computeWaveTable) | function | ×3 | ×3 | The table of the wave as `look` shows it, computed now. | `packages/agent-factory/src/wave/wave-table.ts:52-81` |
| [`waveTable`](#interface-waveTable) | function | ×1 | ×1 | The wave `waveId`'s table: its kept one once final, else computed now. | `packages/agent-factory/src/wave/wave-table.ts:35-38` |

<a id="interface-computeWaveTable"></a>

**`computeWaveTable`** · `packages/agent-factory/src/wave/wave-table.ts:52-81` · function · ×3 files · ×3 uses

```ts
export async function computeWaveTable(look: WaveLook): Promise<WaveTable>
```

The table of the wave as `look` shows it, computed now.

<a id="interface-waveTable"></a>

**`waveTable`** · `packages/agent-factory/src/wave/wave-table.ts:35-38` · function · ×1 files · ×1 uses

```ts
export async function waveTable(waveId: string): Promise<WaveTable>
```

The wave `waveId`'s table: its kept one once final, else computed now.
