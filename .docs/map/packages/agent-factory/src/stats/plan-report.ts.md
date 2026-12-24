# `packages/agent-factory/src/stats/plan-report.ts`

Builds a plan's report: cost, time, reviews, failures and a closing summary per wave and task.

The same numbers serve the read-only report action and the report document in the plan's store. The document is rewritten when a wave of the plan merges and when the plan lands, and holds the details that the short landing card only counts.

Consumes:
- Wave files, task records and kept runs of the plan; costs all come from agents/metrics.ts
- The plan's logs of map use, cold resumes and tool failures, its points, feedback and contract decisions
- Git history of the wave's merge, to find added `scripts/migrate-*.ts` files

Provides:
- The figures of `plans.report`, which writes nothing
- `run/report.md` in the plan's store
- A wave's closing notes and contract decisions for other views

Invariants:
- Costs stay unrounded dollars and null when unknown; only the text formats them
- The document is written under a lock per plan store and rebuilt whole from state each time

State:
- `run/report.md` and the map report in the plan's store

Facts:
- Only writing the document scans for new cold resumes; the action shows what is already logged
- Supervisor failures are in the factory home's log and are assigned to a plan by time, between its first wave start and last wave end
- Probes (lookups that fail normally) are counted apart from failures
- An unreadable map-use log fails the report and names the file, while a failed migration lookup becomes a line in the summary
- A wave's last closing event restates the closing whole, so earlier ones are ignored; decisions repeat across turns and are deduplicated
- The plan's architect and scouts belong to no wave, so their cost is added once beside the waves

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
| [`writePlanReport`](#interface-writePlanReport) | function | ×2 | ×2 | Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that… | `packages/agent-factory/src/stats/plan-report.ts:385-403` |
| [`coldResumeText`](#interface-coldResumeText) | function | ×1 | ×1 | Each role's cold resumes and their extra cost. | `packages/agent-factory/src/stats/plan-report.ts:232-234` |
| [`orchestratorClosing`](#interface-orchestratorClosing) | function | ×1 | ×1 | The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. | `packages/agent-factory/src/stats/plan-report.ts:408-412` |
| [`planReport`](#interface-planReport) | function | ×1 | ×1 | Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. | `packages/agent-factory/src/stats/plan-report.ts:277-326` |
| [`toolFailureText`](#interface-toolFailureText) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/plan-report.ts:201-204` |
| [`waveDecisions`](#interface-waveDecisions) | function | ×1 | ×1 | The decisions of the wave's own contract, every `decisions` fact of it. | `packages/agent-factory/src/stats/plan-report.ts:466-469` |
| [`waveReport`](#interface-waveReport) | function | ×1 | ×1 | The numbers of `wave` and its agents' runs (a final wave's kept ones); `all` and `records` are a listing's shared reads. | `packages/agent-factory/src/stats/plan-report.ts:124-171` |
| [`ColdResumeSummary`](#interface-ColdResumeSummary) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:221` |
| [`TaskReport`](#interface-TaskReport) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:47-63` |
| [`ToolFailureSummary`](#interface-ToolFailureSummary) | type | ×0 | ×0 | `failures` (oldest first) and `count` leave out probes, `probes` counts them. | `packages/agent-factory/src/stats/plan-report.ts:177` |
| [`WaveReport`](#interface-WaveReport) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:65-89` |
| [`WaveWindow`](#interface-WaveWindow) | type | ×0 | ×0 | When a wave ran: null before it started, `ended` null until it ends. | `packages/agent-factory/src/stats/plan-report.ts:174` |
| [`toolFailureSummary`](#interface-toolFailureSummary) | function | ×0 | ×0 | Per role with any, the plan's failed tool calls and probes: its agents' from the plan's log, the supervisor's from the… | `packages/agent-factory/src/stats/plan-report.ts:185-199` |

<a id="interface-writePlanReport"></a>

**`writePlanReport`** · `packages/agent-factory/src/stats/plan-report.ts:385-403` · function · ×2 files · ×2 uses

```ts
export async function writePlanReport(store: string): Promise<void>
```

Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan.

<a id="interface-coldResumeText"></a>

**`coldResumeText`** · `packages/agent-factory/src/stats/plan-report.ts:232-234` · function · ×1 files · ×1 uses

```ts
export function coldResumeText(summary: ColdResumeSummary): string
```

Each role's cold resumes and their extra cost.

<a id="interface-orchestratorClosing"></a>

**`orchestratorClosing`** · `packages/agent-factory/src/stats/plan-report.ts:408-412` · function · ×1 files · ×1 uses

```ts
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing
```

The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is [].

<a id="interface-planReport"></a>

**`planReport`** · `packages/agent-factory/src/stats/plan-report.ts:277-326` · function · ×1 files · ×1 uses

```ts
export async function planReport(store: string)
```

Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing.

<a id="interface-toolFailureText"></a>

**`toolFailureText`** · `packages/agent-factory/src/stats/plan-report.ts:201-204` · function · ×1 files · ×1 uses

```ts
export function toolFailureText(summary: ToolFailureSummary): string
```

<a id="interface-waveDecisions"></a>

**`waveDecisions`** · `packages/agent-factory/src/stats/plan-report.ts:466-469` · function · ×1 files · ×1 uses

```ts
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]>
```

The decisions of the wave's own contract, every `decisions` fact of it.

<a id="interface-waveReport"></a>

**`waveReport`** · `packages/agent-factory/src/stats/plan-report.ts:124-171` · function · ×1 files · ×1 uses

```ts
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[], records: ReadonlyMap<string, TaskRecord>): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null }>
```

The numbers of `wave` and its agents' runs (a final wave's kept ones); `all` and `records` are a listing's shared reads.

<a id="interface-ColdResumeSummary"></a>

**`ColdResumeSummary`** · `packages/agent-factory/src/stats/plan-report.ts:221` · type · ×0 files · ×0 uses

```ts
export type ColdResumeSummary
```

<a id="interface-TaskReport"></a>

**`TaskReport`** · `packages/agent-factory/src/stats/plan-report.ts:47-63` · type · ×0 files · ×0 uses

```ts
export type TaskReport
```

<a id="interface-ToolFailureSummary"></a>

**`ToolFailureSummary`** · `packages/agent-factory/src/stats/plan-report.ts:177` · type · ×0 files · ×0 uses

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

**`WaveWindow`** · `packages/agent-factory/src/stats/plan-report.ts:174` · type · ×0 files · ×0 uses

```ts
export type WaveWindow
```

When a wave ran: null before it started, `ended` null until it ends.

<a id="interface-toolFailureSummary"></a>

**`toolFailureSummary`** · `packages/agent-factory/src/stats/plan-report.ts:185-199` · function · ×0 files · ×0 uses

```ts
export async function toolFailureSummary(store: string, windows: readonly WaveWindow[]): Promise<ToolFailureSummary>
```

Per role with any, the plan's failed tool calls and probes: its agents' from the plan's log, the supervisor's from the factory
home's log while the plan's waves ran (from the first start to the last end, open while one has not ended).
