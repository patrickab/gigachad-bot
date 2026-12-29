# `packages/agent-factory/src/wave/wave-table.ts`

Computes a wave's statistics table: tokens, time and cost of every agent, sums per role, and how the work flowed.

It lets people compare what each agent of a wave (coders, reviewer, orchestrator, scouts) spent and where the wave lost time. A finished wave answers the table recorded at its end, so the figures outlive the session files; the table of a live wave, or of a finished one without that record, is computed on request.

Consumes:
- Agent sessions found through the agent records, a task agent's through its task's view; a chat thread's transcript is read as if it were a Pi session file
- A task session's factory-task, factory-state and factory-gate entries, from which its state spans are rebuilt
- The wave's events for when tasks were declared, when the first one started, when the review began and each task's verdicts

Provides:
- The table that wave-kept.ts records when a wave ends, and that answers and insights read
- Per task agent where its time went and its rounds with their cost, which insights cannot compute once the session files are gone
- A thread's transcript out of reach is told to the caller of the computation, whose table then lacks those figures

Invariants:
- In the flow, gate time is a span of its own and not a coder's running time
- No agent's brief or notice gets this table

Facts:
- Gate entries of one round are written together at its end, but their timestamps can differ by milliseconds: gate entries with no other custom entry between them are one batch, and their summed durations are laid out backwards from the last one
- A table kept before a figure existed lacks it, so a new figure must be an optional field
- Token counts of tool arguments, tool results and text are estimates from character counts; the table carries a note saying so
- A coder's time waiting for an answer comes from its task's state times and is added to the session's own waiting time
- Figures are null for an agent without any readable session; its row still appears, except an orchestrator's or that of a task whose record is gone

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

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`computeWaveTable`](#interface-computeWaveTable) | function | ×2 | ×2 | The table of the wave as `look` shows it, computed now; `onPartial` is called when a thread's transcript is out of… | `packages/agent-factory/src/wave/wave-table.ts:57-93` |
| [`ESTIMATED`](#interface-ESTIMATED) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-table.ts:34` |
| [`waveTable`](#interface-waveTable) | function | ×1 | ×1 | The wave `waveId`'s table: its kept one once final, else computed now. | `packages/agent-factory/src/wave/wave-table.ts:38-41` |

<a id="interface-computeWaveTable"></a>

**`computeWaveTable`** · `packages/agent-factory/src/wave/wave-table.ts:57-93` · function · ×2 files · ×2 uses

```ts
export async function computeWaveTable(look: WaveLook, onPartial: () => void = () => {}): Promise<WaveTable>
```

The table of the wave as `look` shows it, computed now; `onPartial` is called when a thread's transcript is out of reach.

<a id="interface-ESTIMATED"></a>

**`ESTIMATED`** · `packages/agent-factory/src/wave/wave-table.ts:34` · constant · ×1 files · ×1 uses

```ts
export const ESTIMATED
```

<a id="interface-waveTable"></a>

**`waveTable`** · `packages/agent-factory/src/wave/wave-table.ts:38-41` · function · ×1 files · ×1 uses

```ts
export async function waveTable(waveId: string): Promise<WaveTable>
```

The wave `waveId`'s table: its kept one once final, else computed now.
