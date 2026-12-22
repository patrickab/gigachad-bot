# `packages/agent-factory/src/wave/wave-kept.ts`

The kept record of a final wave: its runs and its tasks' facts as its look computed them and its table (`keptOf`, the…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/scripts/waves-list-sample.ts`](../../scripts/waves-list-sample.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordWaveKept`](#interface-recordWaveKept) | function | ×2 | ×2 | Records the final wave `id`'s kept record (a `kept` event), its and its tasks' running scouts cancelled first. | `packages/agent-factory/src/wave/wave-kept.ts:30-35` |
| [`keptOf`](#interface-keptOf) | function | ×1 | ×1 | The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its… | `packages/agent-factory/src/wave/wave-kept.ts:17-22` |

<a id="interface-recordWaveKept"></a>

**`recordWaveKept`** · `packages/agent-factory/src/wave/wave-kept.ts:30-35` · function · ×2 files · ×2 uses

```ts
export async function recordWaveKept(id: string): Promise<void>
```

Records the final wave `id`'s kept record (a `kept` event), its and its tasks' running scouts cancelled first.

<a id="interface-keptOf"></a>

**`keptOf`** · `packages/agent-factory/src/wave/wave-kept.ts:17-22` · function · ×1 files · ×1 uses

```ts
export async function keptOf(look: WaveLook): Promise<Kept>
```

The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its table.
