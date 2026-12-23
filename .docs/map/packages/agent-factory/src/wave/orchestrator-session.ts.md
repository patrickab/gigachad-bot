# `packages/agent-factory/src/wave/orchestrator-session.ts`

A wave's orchestrator session as a look reads it (`readWaveOrchestrator`): its turns with their calls, answers and…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveOrchestrator`](#interface-WaveOrchestrator) | type | ×3 | ×6 | A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions… | `packages/agent-factory/src/wave/orchestrator-session.ts:87` |
| [`isWavesAddCall`](#interface-isWavesAddCall) | constant | ×3 | ×3 | An orchestrator's `factory` call adding tasks to its wave (`waves.add`). | `packages/agent-factory/src/wave/orchestrator-session.ts:26` |
| [`turnsTime`](#interface-turnsTime) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/orchestrator-session.ts:110-112` |
| [`readWaveOrchestrator`](#interface-readWaveOrchestrator) | function | ×1 | ×1 | The orchestrator of `wave`, null before its first turn; `events`: the wave's log, `waveRecords`: its agent records. | `packages/agent-factory/src/wave/orchestrator-session.ts:90-108` |

<a id="interface-WaveOrchestrator"></a>

**`WaveOrchestrator`** · `packages/agent-factory/src/wave/orchestrator-session.ts:87` · type · ×3 files · ×6 uses

```ts
export type WaveOrchestrator
```

A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions its
turns answered, its last recorded launch. Subjects come from the turns recorded by the wave's launches.

<a id="interface-isWavesAddCall"></a>

**`isWavesAddCall`** · `packages/agent-factory/src/wave/orchestrator-session.ts:26` · constant · ×3 files · ×3 uses

```ts
export const isWavesAddCall
```

An orchestrator's `factory` call adding tasks to its wave (`waves.add`).

<a id="interface-turnsTime"></a>

**`turnsTime`** · `packages/agent-factory/src/wave/orchestrator-session.ts:110-112` · function · ×2 files · ×2 uses

```ts
export function turnsTime(turns: SessionTurn[]): number
```

<a id="interface-readWaveOrchestrator"></a>

**`readWaveOrchestrator`** · `packages/agent-factory/src/wave/orchestrator-session.ts:90-108` · function · ×1 files · ×1 uses

```ts
export async function readWaveOrchestrator(wave: WaveDeclaration, events: WaveEvent[], waveRecords: readonly AgentRecord[]): Promise<WaveOrchestrator | null>
```

The orchestrator of `wave`, null before its first turn; `events`: the wave's log, `waveRecords`: its agent records.
