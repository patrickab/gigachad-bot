# `packages/agent-factory/src/stats/plan-report.ts`

A plan's numbers per wave and task, and its agents' failed tool calls: `waveReport` builds a wave's once for the action…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](tool-failures.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writePlanReport`](#interface-writePlanReport) | function | ×2 | ×2 | Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that… | `packages/agent-factory/src/stats/plan-report.ts:384-402` |
| [`coldResumeText`](#interface-coldResumeText) | function | ×1 | ×1 | Each role's cold resumes and their extra cost. | `packages/agent-factory/src/stats/plan-report.ts:231-233` |
| [`orchestratorClosing`](#interface-orchestratorClosing) | function | ×1 | ×1 | The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. | `packages/agent-factory/src/stats/plan-report.ts:407-411` |
| [`planReport`](#interface-planReport) | function | ×1 | ×1 | Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. | `packages/agent-factory/src/stats/plan-report.ts:276-325` |
| [`toolFailureText`](#interface-toolFailureText) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/plan-report.ts:200-203` |
| [`waveDecisions`](#interface-waveDecisions) | function | ×1 | ×1 | The decisions of the wave's own contract, every `decisions` fact of it. | `packages/agent-factory/src/stats/plan-report.ts:465-468` |
| [`waveReport`](#interface-waveReport) | function | ×1 | ×1 | The numbers of `wave` and its agents' runs (a final wave's kept ones); `all` and `records` are a listing's shared reads. | `packages/agent-factory/src/stats/plan-report.ts:124-170` |
| [`ColdResumeSummary`](#interface-ColdResumeSummary) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:220` |
| [`TaskReport`](#interface-TaskReport) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:47-63` |
| [`ToolFailureSummary`](#interface-ToolFailureSummary) | type | ×0 | ×0 | `failures` (oldest first) and `count` leave out probes, `probes` counts them. | `packages/agent-factory/src/stats/plan-report.ts:176` |
| [`WaveReport`](#interface-WaveReport) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:65-89` |
| [`WaveWindow`](#interface-WaveWindow) | type | ×0 | ×0 | When a wave ran: null before it started, `ended` null until it ends. | `packages/agent-factory/src/stats/plan-report.ts:173` |
| [`toolFailureSummary`](#interface-toolFailureSummary) | function | ×0 | ×0 | Per role with any, the plan's failed tool calls and probes: its agents' from the plan's log, the supervisor's from the… | `packages/agent-factory/src/stats/plan-report.ts:184-198` |

<a id="interface-writePlanReport"></a>

**`writePlanReport`** · `packages/agent-factory/src/stats/plan-report.ts:384-402` · function · ×2 files · ×2 uses

```ts
export async function writePlanReport(store: string): Promise<void>
```

Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan.

<a id="interface-coldResumeText"></a>

**`coldResumeText`** · `packages/agent-factory/src/stats/plan-report.ts:231-233` · function · ×1 files · ×1 uses

```ts
export function coldResumeText(summary: ColdResumeSummary): string
```

Each role's cold resumes and their extra cost.

<a id="interface-orchestratorClosing"></a>

**`orchestratorClosing`** · `packages/agent-factory/src/stats/plan-report.ts:407-411` · function · ×1 files · ×1 uses

```ts
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing
```

The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is [].

<a id="interface-planReport"></a>

**`planReport`** · `packages/agent-factory/src/stats/plan-report.ts:276-325` · function · ×1 files · ×1 uses

```ts
export async function planReport(store: string)
```

Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing.

<a id="interface-toolFailureText"></a>

**`toolFailureText`** · `packages/agent-factory/src/stats/plan-report.ts:200-203` · function · ×1 files · ×1 uses

```ts
export function toolFailureText(summary: ToolFailureSummary): string
```

<a id="interface-waveDecisions"></a>

**`waveDecisions`** · `packages/agent-factory/src/stats/plan-report.ts:465-468` · function · ×1 files · ×1 uses

```ts
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]>
```

The decisions of the wave's own contract, every `decisions` fact of it.

<a id="interface-waveReport"></a>

**`waveReport`** · `packages/agent-factory/src/stats/plan-report.ts:124-170` · function · ×1 files · ×1 uses

```ts
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[], records: ReadonlyMap<string, TaskRecord>): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null }>
```

The numbers of `wave` and its agents' runs (a final wave's kept ones); `all` and `records` are a listing's shared reads.

<a id="interface-ColdResumeSummary"></a>

**`ColdResumeSummary`** · `packages/agent-factory/src/stats/plan-report.ts:220` · type · ×0 files · ×0 uses

```ts
export type ColdResumeSummary
```

<a id="interface-TaskReport"></a>

**`TaskReport`** · `packages/agent-factory/src/stats/plan-report.ts:47-63` · type · ×0 files · ×0 uses

```ts
export type TaskReport
```

<a id="interface-ToolFailureSummary"></a>

**`ToolFailureSummary`** · `packages/agent-factory/src/stats/plan-report.ts:176` · type · ×0 files · ×0 uses

```ts
export type ToolFailureSummary
```

`failures` (oldest first) and `count` leave out probes, `probes` counts them.

<a id="interface-WaveReport"></a>

**`WaveReport`** · `packages/agent-factory/src/stats/plan-report.ts:65-89` · type · ×0 files · ×0 uses

```ts
export type WaveReport
```

<a id="interface-WaveWindow"></a>

**`WaveWindow`** · `packages/agent-factory/src/stats/plan-report.ts:173` · type · ×0 files · ×0 uses

```ts
export type WaveWindow
```

When a wave ran: null before it started, `ended` null until it ends.

<a id="interface-toolFailureSummary"></a>

**`toolFailureSummary`** · `packages/agent-factory/src/stats/plan-report.ts:184-198` · function · ×0 files · ×0 uses

```ts
export async function toolFailureSummary(store: string, windows: readonly WaveWindow[]): Promise<ToolFailureSummary>
```

Per role with any, the plan's failed tool calls and probes: its agents' from the plan's log, the supervisor's from the factory
home's log while the plan's waves ran (from the first start to the last end, open while one has not ended).
