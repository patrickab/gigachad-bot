# `packages/agent-factory/src/stats`

?

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`cold-resumes.ts`](stats/cold-resumes.ts.md)         | Cold resumes of a plan's sessions (`run/cold-resumes.jsonl` of its store, a `Log` of `memory-store`): requests sent… |
| [`insights-errors.ts`](stats/insights-errors.ts.md)   | The `insights` answer's failure sections (contract insights-sections): failed tool calls per tool from the tool-failure… |
| [`insights-roles.ts`](stats/insights-roles.ts.md)     | The per-role sections of the `insights` answer (contract insights-sections): context cost, tool input share,… |
| [`insights-runtime.ts`](stats/insights-runtime.ts.md) | The `runtime` section of the `insights` answer (contract insights-sections): each covered wave's wall time split into… |
| [`insights-specs.ts`](stats/insights-specs.ts.md)     | The `specifications` section of the `insights` answer (contract insights-sections): per specification served by the… |
| [`insights.ts`](stats/insights.ts.md)                 | The `insights` answer (contract insights-answer): what the waves' tables hold, aggregated per role, per task and per… |
| [`plan-report.ts`](stats/plan-report.ts.md)           | A plan's numbers per wave and task, and its agents' failed tool calls: `waveReport` builds a wave's once for the action… |
| [`tool-failures.ts`](stats/tool-failures.ts.md)       | Tool calls that ended in an error, recorded by every agent's pi (`recordToolFailures`: `pi/factory-agent.ts` for the… |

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
| [`writePlanReport`](stats/plan-report.ts.md#interface-writePlanReport) | function | ×2 | ×2 | Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that… | `packages/agent-factory/src/stats/plan-report.ts:385-403` |
| [`InsightWave`](stats/insights.ts.md#interface-InsightWave) | type | ×1 | ×1 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:34-45` |
| [`ToolFailure`](stats/tool-failures.ts.md#interface-ToolFailure) | type | ×1 | ×1 |  | `packages/agent-factory/src/stats/tool-failures.ts:22` |
| [`coldResumeText`](stats/plan-report.ts.md#interface-coldResumeText) | function | ×1 | ×1 | Each role's cold resumes and their extra cost. | `packages/agent-factory/src/stats/plan-report.ts:232-234` |
| [`insights`](stats/insights.ts.md#interface-insights) | function | ×1 | ×1 | The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when… | `packages/agent-factory/src/stats/insights.ts:94-105` |
| [`insightsOf`](stats/insights.ts.md#interface-insightsOf) | function | ×1 | ×1 | The `Insights` of `input`'s waves. | `packages/agent-factory/src/stats/insights.ts:60-91` |
| [`orchestratorClosing`](stats/plan-report.ts.md#interface-orchestratorClosing) | function | ×1 | ×1 | The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. | `packages/agent-factory/src/stats/plan-report.ts:408-412` |
| [`planReport`](stats/plan-report.ts.md#interface-planReport) | function | ×1 | ×1 | Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. | `packages/agent-factory/src/stats/plan-report.ts:277-326` |
| [`toolFailureText`](stats/plan-report.ts.md#interface-toolFailureText) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/plan-report.ts:201-204` |
| [`waveDecisions`](stats/plan-report.ts.md#interface-waveDecisions) | function | ×1 | ×1 | The decisions of the wave's own contract, every `decisions` fact of it. | `packages/agent-factory/src/stats/plan-report.ts:466-469` |
| [`waveReport`](stats/plan-report.ts.md#interface-waveReport) | function | ×1 | ×1 | The numbers of `wave` and its agents' runs (a final wave's kept ones); `all` and `records` are a listing's shared reads. | `packages/agent-factory/src/stats/plan-report.ts:124-171` |

**`recordToolFailures`** · `packages/agent-factory/src/stats/tool-failures.ts:30-56` · function · ×2 files · ×2 uses

```ts
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void
```

Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded).

**`writePlanReport`** · `packages/agent-factory/src/stats/plan-report.ts:385-403` · function · ×2 files · ×2 uses

```ts
export async function writePlanReport(store: string): Promise<void>
```

Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan.

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:34-45` · type · ×1 files · ×1 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

**`ToolFailure`** · `packages/agent-factory/src/stats/tool-failures.ts:22` · type · ×1 files · ×1 uses

```ts
export type ToolFailure
```

**`coldResumeText`** · `packages/agent-factory/src/stats/plan-report.ts:232-234` · function · ×1 files · ×1 uses

```ts
export function coldResumeText(summary: ColdResumeSummary): string
```

Each role's cold resumes and their extra cost.

**`insights`** · `packages/agent-factory/src/stats/insights.ts:94-105` · function · ×1 files · ×1 uses

```ts
export async function insights(wave?: string): Promise<Insights>
```

The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when none).

**`insightsOf`** · `packages/agent-factory/src/stats/insights.ts:60-91` · function · ×1 files · ×1 uses

```ts
export function insightsOf(input: InsightsInput): Insights
```

The `Insights` of `input`'s waves.

**`orchestratorClosing`** · `packages/agent-factory/src/stats/plan-report.ts:408-412` · function · ×1 files · ×1 uses

```ts
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing
```

The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is [].

**`planReport`** · `packages/agent-factory/src/stats/plan-report.ts:277-326` · function · ×1 files · ×1 uses

```ts
export async function planReport(store: string)
```

Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing.

**`toolFailureText`** · `packages/agent-factory/src/stats/plan-report.ts:201-204` · function · ×1 files · ×1 uses

```ts
export function toolFailureText(summary: ToolFailureSummary): string
```

**`waveDecisions`** · `packages/agent-factory/src/stats/plan-report.ts:466-469` · function · ×1 files · ×1 uses

```ts
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]>
```

The decisions of the wave's own contract, every `decisions` fact of it.

**`waveReport`** · `packages/agent-factory/src/stats/plan-report.ts:124-171` · function · ×1 files · ×1 uses

```ts
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[], records: ReadonlyMap<string, TaskRecord>): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null }>
```

The numbers of `wave` and its agents' runs (a final wave's kept ones); `all` and `records` are a listing's shared reads.
