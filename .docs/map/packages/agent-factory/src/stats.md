# `packages/agent-factory/src/stats`

Measures the factory's work: cost, time, machine use and failures per role, task and plan, as statistics and reports.

The figures show where money, time and the machine's capacity go when agents build a plan, which tools and model providers fail, and how well estimates held. They come in two forms: the insights answer, over all finished waves (batches of tasks built and merged together) with a kept record or over a single wave, and the report of one plan. An unknown cost or time is null and not 0, but a model call that reports no cost counts as 0.

While agents run, `tool-failures.ts` logs failed tool calls into the plan's store, or into the factory home when there is no plan, from a hook in Pi and, for agents that run as engine threads, from the follower of their thread. For the insights answer, `insights.ts` reads the waves' records, the recorded run facts and the failure logs of the waves' plans (the factory home's for a single wave without a plan), and passes them to the `insights-*` files, which each compute one or more sections. `plan-report.ts` computes a plan's figures from its waves and tasks and takes machine use and task times from the same insights core. When a wave merges or the plan lands, it also scans for cold resumes (requests sent after the model's prompt cache expired) and rewrites `run/report.md` in the plan's store.

## Where to change

- Add a section or figure to the statistics answer: `packages/agent-factory/src/stats/insights.ts`
- Change what the plan's report document shows: `packages/agent-factory/src/stats/plan-report.ts`
- Change which activity a moment of a wave is counted as: `packages/agent-factory/src/stats/insights-runtime.ts`
- Change how a request is judged to have lost its prompt cache, or its extra cost: `packages/agent-factory/src/stats/cold-resumes.ts`
- Change which failed tool calls are recorded: `packages/agent-factory/src/stats/tool-failures.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`cold-resumes.ts`](stats/cold-resumes.ts.md)               | Finds and logs agent requests sent after the model's prompt cache expired, with what the lost cache cost. |
| [`insights-errors.ts`](stats/insights-errors.ts.md)         | Computes the failure part of the factory's statistics: failed tool calls, probes and model provider incidents. |
| [`insights-machine.ts`](stats/insights-machine.ts.md)       | Computes the machine part of the factory's statistics: what commands and agents used, and how long work stalled. |
| [`insights-roles.ts`](stats/insights-roles.ts.md)           | Computes the factory's statistics per agent role: context cost, tool input, coordination overhead and waiting. |
| [`insights-runtime.ts`](stats/insights-runtime.ts.md)       | Splits each wave's elapsed time into agents, checks, landing, and the waits in queues, for reviews and for answers. |
| [`insights-specs.ts`](stats/insights-specs.ts.md)           | Compares what each specification asked for with what building it took: waves, tasks, rounds, cost and duration. |
| [`insights-task-times.ts`](stats/insights-task-times.ts.md) | Computes where each task's time went (queue, model, tools, tests, review) and how much of its work was discarded. |
| [`insights.ts`](stats/insights.ts.md)                       | Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan. |
| [`plan-report.ts`](stats/plan-report.ts.md)                 | Builds a plan's report: cost, time and reviews per wave and task, with failures, machine use and a closing summary. |
| [`tool-failures.ts`](stats/tool-failures.ts.md)             | Records failed tool calls of the factory's Pi agents and the supervisor, and reads those logs back. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordToolFailures`](stats/tool-failures.ts.md#interface-recordToolFailures) | function | ×2 | ×2 | Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is… | `packages/agent-factory/src/stats/tool-failures.ts:30-56` |
| [`writePlanReport`](stats/plan-report.ts.md#interface-writePlanReport) | function | ×2 | ×2 | Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that… | `packages/agent-factory/src/stats/plan-report.ts:572-583` |
| [`InsightWave`](stats/insights.ts.md#interface-InsightWave) | type | ×1 | ×1 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:39-50` |
| [`ToolFailure`](stats/tool-failures.ts.md#interface-ToolFailure) | type | ×1 | ×1 |  | `packages/agent-factory/src/stats/tool-failures.ts:22` |
| [`coldResumeText`](stats/plan-report.ts.md#interface-coldResumeText) | function | ×1 | ×1 | Each role's cold resumes and their extra cost. | `packages/agent-factory/src/stats/plan-report.ts:244-246` |
| [`insights`](stats/insights.ts.md#interface-insights) | function | ×1 | ×1 | The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when… | `packages/agent-factory/src/stats/insights.ts:105-120` |
| [`insightsOf`](stats/insights.ts.md#interface-insightsOf) | function | ×1 | ×1 | The `Insights` of `input`'s waves. | `packages/agent-factory/src/stats/insights.ts:65-99` |
| [`orchestratorClosing`](stats/plan-report.ts.md#interface-orchestratorClosing) | function | ×1 | ×1 | The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. | `packages/agent-factory/src/stats/plan-report.ts:588-592` |
| [`planReport`](stats/plan-report.ts.md#interface-planReport) | function | ×1 | ×1 | Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. | `packages/agent-factory/src/stats/plan-report.ts:355-397` |
| [`toolFailureText`](stats/plan-report.ts.md#interface-toolFailureText) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/plan-report.ts:213-216` |
| [`waveDecisions`](stats/plan-report.ts.md#interface-waveDecisions) | function | ×1 | ×1 | The decisions of the wave's own contract, every `decisions` fact of it. | `packages/agent-factory/src/stats/plan-report.ts:646-649` |
| [`waveReport`](stats/plan-report.ts.md#interface-waveReport) | function | ×1 | ×1 | The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's… | `packages/agent-factory/src/stats/plan-report.ts:130-177` |

**`recordToolFailures`** · `packages/agent-factory/src/stats/tool-failures.ts:30-56` · function · ×2 files · ×2 uses

```ts
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void
```

Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded).

**`writePlanReport`** · `packages/agent-factory/src/stats/plan-report.ts:572-583` · function · ×2 files · ×2 uses

```ts
export async function writePlanReport(store: string): Promise<void>
```

Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan.

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:39-50` · type · ×1 files · ×1 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

**`ToolFailure`** · `packages/agent-factory/src/stats/tool-failures.ts:22` · type · ×1 files · ×1 uses

```ts
export type ToolFailure
```

**`coldResumeText`** · `packages/agent-factory/src/stats/plan-report.ts:244-246` · function · ×1 files · ×1 uses

```ts
export function coldResumeText(summary: ColdResumeSummary): string
```

Each role's cold resumes and their extra cost.

**`insights`** · `packages/agent-factory/src/stats/insights.ts:105-120` · function · ×1 files · ×1 uses

```ts
export async function insights({ wave, ...asked }: { wave?: string } & Partial<TimeWindow>): Promise<Insights>
```

The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when
none). `from` and `to` as `machineWindow` takes them.

**`insightsOf`** · `packages/agent-factory/src/stats/insights.ts:65-99` · function · ×1 files · ×1 uses

```ts
export function insightsOf(input: InsightsInput): Insights
```

The `Insights` of `input`'s waves.

**`orchestratorClosing`** · `packages/agent-factory/src/stats/plan-report.ts:588-592` · function · ×1 files · ×1 uses

```ts
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing
```

The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is [].

**`planReport`** · `packages/agent-factory/src/stats/plan-report.ts:355-397` · function · ×1 files · ×1 uses

```ts
export async function planReport(store: string)
```

Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing.

**`toolFailureText`** · `packages/agent-factory/src/stats/plan-report.ts:213-216` · function · ×1 files · ×1 uses

```ts
export function toolFailureText(summary: ToolFailureSummary): string
```

**`waveDecisions`** · `packages/agent-factory/src/stats/plan-report.ts:646-649` · function · ×1 files · ×1 uses

```ts
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]>
```

The decisions of the wave's own contract, every `decisions` fact of it.

**`waveReport`** · `packages/agent-factory/src/stats/plan-report.ts:130-177` · function · ×1 files · ×1 uses

```ts
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[]): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null; look: WaveLook }>
```

The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's shared read.
