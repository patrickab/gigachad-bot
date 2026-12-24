# `packages/agent-factory/src/wave/orchestrator-session.ts`

Reads back a wave orchestrator's session: its turns, tool calls, usage, current work and answers to coders' questions.

The orchestrator is the agent that plans a wave and steers its coders. The wave views, the orchestrator listings and the plan report use this reading to show what it did and what it is doing now. It only reads; running the turns is orchestrator.ts's work.

Consumes:
- The session's entries, in one shape whether they come from a Pi session file or an engine thread's transcript
- The session cache of the task views, which stores its turns together with its summary
- The wave's log: orchestrator launches carry what each turn works on, task events give the asking task's id
- The lock in the orchestrator's directory that is held while a turn runs

Provides:
- One read of the session per look, null before the first turn
- Per coder question the text that actually reached the coder, empty when nothing was sent
- The test whether a call adds tasks to the wave, shared with the wave's role figures

Invariants:
- An answer is only what the turn sent the asking task with tasks.message, and a refused call delivered nothing; the turn's last message reaches no coder
- What a turn works on comes from the recorded launches, never from the prompt text
- A changed shape of a turn raises `SNAPSHOT_VERSION`, else turns cached on disk in the old shape are answered
- Only what the session's entries alone say is cached; what depends on the wave's log or the turn lock is worked out on every look

Facts:
- The running turn is the latest launch's while the turn lock is held, which also holds before its prompt reaches the session file
- A user message starts a new turn; entries before the first one are dropped
- A tasks.message call may name the task by key, by id, or by a prefix of the id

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
