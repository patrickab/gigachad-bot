# `packages/agent-factory/src/wave/wave-kept.ts`

Saves a finished wave's agent runs, task facts and result table in its log, so later views need not recompute them

Once a wave (a group of coding tasks sharing one branch) has merged or been cancelled, its figures no longer change. Storing them in the wave's own log lets a reader show an ended wave from that log alone.

Consumes:
- The computed look at a wave: its runs, tasks and start and end times
- The wave's result table
- Whether a session summary read for the look lacked its threads' messages

Provides:
- The one builder of the kept record, shared by recording and by views of ended waves that have none
- Recording that record on the wave's log, or nothing and the answer that it was not taken

Invariants:
- Scouts of the wave and of its started tasks are cancelled before the record is taken, except the map update of a merged wave, which goes on
- A wave without an end time has no kept record: asking for one is refused
- No record is written while a thread's transcript is out of reach, for the runs' figures or the table's, since it would miss those figures for good

Facts:
- It is recorded by the runner's change to a final stage (wave-process.ts), by a later look of the runner while it is missing (wave-runner.ts) and by a cancellation (wave-cancel.ts); the last record wins
- A missing record is taken later by the wave's runner; a thread the engine lost does not count as out of reach
- The completeness checks belong to recording: the builder alone, as views/tree-input.ts calls it, returns a record even when transcripts are missing
- Runs are copied field by field: a new field on a run reaches the record only when it is added here
- The record of a merged wave holds a map update still running as an inactive run with what it had spent by then; its later cost and time are missing there

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordWaveKept`](#interface-recordWaveKept) | function | ×3 | ×3 | Records the final wave `id`'s kept record (a `kept` event), its and its tasks' running scouts cancelled first; a merged… | `packages/agent-factory/src/wave/wave-kept.ts:38-49` |
| [`keptOf`](#interface-keptOf) | function | ×1 | ×1 | The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its… | `packages/agent-factory/src/wave/wave-kept.ts:22-27` |

<a id="interface-recordWaveKept"></a>

**`recordWaveKept`** · `packages/agent-factory/src/wave/wave-kept.ts:38-49` · function · ×3 files · ×3 uses

```ts
export async function recordWaveKept(id: string): Promise<boolean>
```

Records the final wave `id`'s kept record (a `kept` event), its and its tasks' running scouts cancelled first; a merged
wave's map update goes on. False, nothing recorded, when a thread's transcript is out of reach.

<a id="interface-keptOf"></a>

**`keptOf`** · `packages/agent-factory/src/wave/wave-kept.ts:22-27` · function · ×1 files · ×1 uses

```ts
export async function keptOf(look: WaveLook, onPartial?: () => void): Promise<Kept>
```

The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its table.
