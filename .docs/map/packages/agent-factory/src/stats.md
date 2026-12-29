# `packages/agent-factory/src/stats`

Measures the factory's work: cost, time, machine use and failures per role, task and plan, as statistics and reports.

The figures show where money, time and the machine's capacity go when agents build a plan, how often and how long waves (batches of tasks built and merged together) stood still, which tools and model providers fail, how agents' hand-overs of their results went, and how well estimates held. They come in three forms: the insights answer, over all finished waves with a kept record or over a single wave, the report of one plan, and exports for programs that keep the figures, what reviews found and what the reviewers were given. In the insights answer and the figures export an unknown cost or time is null and not 0, but a model call that reports no cost counts as 0.

For the insights answer, `insights.ts` reads the waves' records, the recorded run facts and the logs of failed tool calls of the waves' plans (the factory home's for a single wave without a plan), which `agents/tool-failures.ts` writes while agents run, and passes them to the `insights-*` files that compute one or more sections each; `insights-card.ts` then turns the answer into its card and text. The standstills come from each wave's log and run facts, never from a recorded duration (`insights-standstills.ts`). Over all waves, not for a single one, `insights-summary.ts` also says by fixed rules what stands out in the recent waves against those before. `insights-comparison.ts` measures each wave from its start to its merge, apart from its waiting for earlier waves, and compares the merged waves before and after a given time or factory release. `insights-hand-overs.ts` counts the recorded hand-over turns per role and path (a tool call or a JSON text); only the scope of all waves holds those of agents that work for no wave. `figures-export.ts` turns the finished waves with a kept record, their tasks, agents and reviews, the logged reviews of workspaces and the recorded gate runs into rows without free text, taking the figures from the same computations and the waves' kept tables; its message rows, one per message the factory's pools still store and without what it says, come from `message-rows.ts`. `reviews-export.ts` answers, for the same reviews, their findings with what became of them and, by review id, their prompt, patch and report, from the waves' and workspaces' logs, the plans' points and the reviewers' session folders; what those do not hold is null. `plan-report.ts` computes a plan's figures from its waves and tasks and takes machine use and task times from the same insights core. When a wave merges or the plan lands, it also scans for cold resumes (requests sent after the model's prompt cache expired) and rewrites `run/report.md` in the plan's store.

## Where to change

- Add a section or figure to the statistics answer: `packages/agent-factory/src/stats/insights.ts`
- Add a field to the rows that programs keep: `packages/agent-factory/src/stats/figures-export.ts`, `packages/agent-factory/src/stats/message-rows.ts`, `packages/agent-factory/src/stats/reviews-export.ts`
- Change how the statistics answer reads as a card: `packages/agent-factory/src/stats/insights-card.ts`
- Change what the statistics summary calls out and its thresholds: `packages/agent-factory/src/stats/insights-summary.ts`
- Change what the plan's report document shows: `packages/agent-factory/src/stats/plan-report.ts`
- Change which waves count as before or after a change, or what is compared: `packages/agent-factory/src/stats/insights-comparison.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`cold-resumes.ts`](stats/cold-resumes.ts.md)                 | Finds and logs agent requests sent after the model's prompt cache expired, with what the lost cache cost. |
| [`figures-export.ts`](stats/figures-export.ts.md)             | The `figures.export` answer (contracts factory-figures-answer and review-records): one row per finished wave, its… |
| [`insights-card.ts`](stats/insights-card.ts.md)               | The card of the `insights` answer (`insights.ts`, action `actions/actions-insights.ts`): totals and roles, then a block… |
| [`insights-comparison.ts`](stats/insights-comparison.ts.md)   | The `measures` and `comparison` sections of the `insights` answer (contract insights-comparison): per wave its time… |
| [`insights-errors.ts`](stats/insights-errors.ts.md)           | Computes the failure part of the factory's statistics: failed tool calls, probes and model provider incidents. |
| [`insights-hand-overs.ts`](stats/insights-hand-overs.ts.md)   | The `handOvers` section of `insights`: the recorded hand-over turns of a scope counted per role and path (contract… |
| [`insights-machine.ts`](stats/insights-machine.ts.md)         | Computes the machine part of the factory's statistics: what commands and agents used, and how long work stalled. |
| [`insights-roles.ts`](stats/insights-roles.ts.md)             | Computes the factory's statistics per agent role: context cost, tool input, coordination overhead and waiting. |
| [`insights-runtime.ts`](stats/insights-runtime.ts.md)         | Splits each wave's elapsed time into agents, checks, landing, and the waits in queues, for reviews and for answers. |
| [`insights-specs.ts`](stats/insights-specs.ts.md)             | Compares what each specification asked for with what building it took: waves, tasks, rounds, cost and duration. |
| [`insights-standstills.ts`](stats/insights-standstills.ts.md) | The `standstills` section of the `insights` answer (contract standstill): how often and how long waves stood still, per… |
| [`insights-summary.ts`](stats/insights-summary.ts.md)         | Words what stands out in the factory's recent waves against the weeks before, plus a daily trend and outliers. |
| [`insights-task-times.ts`](stats/insights-task-times.ts.md)   | Computes where each task's time went (queue, model, tools, tests, review) and how much of its work was discarded. |
| [`insights-test-kit.ts`](stats/insights-test-kit.ts.md)       | Builders for the tests of the `insights` sections: `insightWave`, `runFacts` and `launchFact` answer an empty value,… |
| [`insights.ts`](stats/insights.ts.md)                         | Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan. |
| [`message-rows.ts`](stats/message-rows.ts.md)                 | The messages of `figures.export`: one row per message the factory's pools still store, without what it says. |
| [`plan-report.ts`](stats/plan-report.ts.md)                   | Builds a plan's report: cost, time and reviews per wave and task, with failures, machine use and a closing summary. |
| [`reviews-export.ts`](stats/reviews-export.ts.md)             | The `reviews.findings` and `reviews.texts` answers (contract review-records): what reviews of waves and workspaces… |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsightWave`](stats/insights.ts.md#interface-InsightWave) | type | ×2 | ×5 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:40-60` |
| [`writePlanReport`](stats/plan-report.ts.md#interface-writePlanReport) | function | ×2 | ×2 | Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that… | `packages/agent-factory/src/stats/plan-report.ts:575-586` |
| [`coldResumeText`](stats/plan-report.ts.md#interface-coldResumeText) | function | ×1 | ×1 | Each role's cold resumes and their extra cost. | `packages/agent-factory/src/stats/plan-report.ts:248-250` |
| [`figuresExport`](stats/figures-export.ts.md#interface-figuresExport) | function | ×1 | ×1 | `from`: ISO; only the waves, workspace reviews and gate runs that ended at or after it and `messageRows` since it, by… | `packages/agent-factory/src/stats/figures-export.ts:53-72` |
| [`handOversOf`](stats/insights-hand-overs.ts.md#interface-handOversOf) | function | ×1 | ×1 | The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone. | `packages/agent-factory/src/stats/insights-hand-overs.ts:6-11` |
| [`insightWaveOf`](stats/insights.ts.md#interface-insightWaveOf) | function | ×1 | ×1 | The wave from its kept record, else computed now from `look` (read here when the caller has none). | `packages/agent-factory/src/stats/insights.ts:178-199` |
| [`insights`](stats/insights.ts.md#interface-insights) | function | ×1 | ×1 | The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when… | `packages/agent-factory/src/stats/insights.ts:122-138` |
| [`insightsCard`](stats/insights-card.ts.md#interface-insightsCard) | function | ×1 | ×1 | The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a… | `packages/agent-factory/src/stats/insights-card.ts:68-111` |
| [`insightsOf`](stats/insights.ts.md#interface-insightsOf) | function | ×1 | ×1 | The `Insights` of `input`'s waves. | `packages/agent-factory/src/stats/insights.ts:74-116` |
| [`orchestratorClosing`](stats/plan-report.ts.md#interface-orchestratorClosing) | function | ×1 | ×1 | The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. | `packages/agent-factory/src/stats/plan-report.ts:591-595` |
| [`planReport`](stats/plan-report.ts.md#interface-planReport) | function | ×1 | ×1 | Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. | `packages/agent-factory/src/stats/plan-report.ts:361-402` |
| [`reviewFindingsExport`](stats/reviews-export.ts.md#interface-reviewFindingsExport) | function | ×1 | ×1 | `from`: ISO; the findings of the reviews `figures.export` answers for it, by default all. | `packages/agent-factory/src/stats/reviews-export.ts:24-36` |
| [`reviewTextsExport`](stats/reviews-export.ts.md#interface-reviewTextsExport) | function | ×1 | ×1 | `ids`: of reviews as `figures.export` gives them; an unknown one and one of a review marked `unchanged` have no row. | `packages/agent-factory/src/stats/reviews-export.ts:86-98` |
| [`roundsOf`](stats/insights-specs.ts.md#interface-roundsOf) | function | ×1 | ×1 | The task's rounds from its coder or documenter row; 0 without one. | `packages/agent-factory/src/stats/insights-specs.ts:43-47` |
| [`toolFailureText`](stats/plan-report.ts.md#interface-toolFailureText) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/plan-report.ts:217-220` |
| [`waveDecisions`](stats/plan-report.ts.md#interface-waveDecisions) | function | ×1 | ×1 | The decisions of the wave's own contract, every `decisions` fact of it. | `packages/agent-factory/src/stats/plan-report.ts:650-653` |
| [`waveReport`](stats/plan-report.ts.md#interface-waveReport) | function | ×1 | ×1 | The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's… | `packages/agent-factory/src/stats/plan-report.ts:133-181` |

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:40-60` · type · ×2 files · ×5 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

**`writePlanReport`** · `packages/agent-factory/src/stats/plan-report.ts:575-586` · function · ×2 files · ×2 uses

```ts
export async function writePlanReport(store: string): Promise<void>
```

Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan.

**`coldResumeText`** · `packages/agent-factory/src/stats/plan-report.ts:248-250` · function · ×1 files · ×1 uses

```ts
export function coldResumeText(summary: ColdResumeSummary): string
```

Each role's cold resumes and their extra cost.

**`figuresExport`** · `packages/agent-factory/src/stats/figures-export.ts:53-72` · function · ×1 files · ×1 uses

```ts
export async function figuresExport({ from }: { from?: string } = {}): Promise<FiguresExport>
```

`from`: ISO; only the waves, workspace reviews and gate runs that ended at or after it and `messageRows` since it, by default all.

**`handOversOf`** · `packages/agent-factory/src/stats/insights-hand-overs.ts:6-11` · function · ×1 files · ×1 uses

```ts
export function handOversOf(waves: readonly { id: string }[], facts: RunFacts, scope: "all" | "wave"): NonNullable<Insights["handOvers"]>
```

The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone.

**`insightWaveOf`** · `packages/agent-factory/src/stats/insights.ts:178-199` · function · ×1 files · ×1 uses

```ts
export async function insightWaveOf(file: WaveFile, look?: WaveLook): Promise<InsightWave>
```

The wave from its kept record, else computed now from `look` (read here when the caller has none).

**`insights`** · `packages/agent-factory/src/stats/insights.ts:122-138` · function · ×1 files · ×1 uses

```ts
export async function insights({ wave, split, ...asked }: { wave?: string; split?: string } & Partial<TimeWindow>): Promise<Insights>
```

The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when
none). `from` and `to` as `machineWindow` takes them, `split` as `comparisonOf` does, never with `wave`.

**`insightsCard`** · `packages/agent-factory/src/stats/insights-card.ts:68-111` · function · ×1 files · ×1 uses

```ts
export function insightsCard(answer: Insights): FactoryCard
```

The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a line per landed plan; then a block per section.

**`insightsOf`** · `packages/agent-factory/src/stats/insights.ts:74-116` · function · ×1 files · ×1 uses

```ts
export function insightsOf(input: InsightsInput): Insights
```

The `Insights` of `input`'s waves.

**`orchestratorClosing`** · `packages/agent-factory/src/stats/plan-report.ts:591-595` · function · ×1 files · ×1 uses

```ts
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing
```

The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is [].

**`planReport`** · `packages/agent-factory/src/stats/plan-report.ts:361-402` · function · ×1 files · ×1 uses

```ts
export async function planReport(store: string)
```

Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing.

**`reviewFindingsExport`** · `packages/agent-factory/src/stats/reviews-export.ts:24-36` · function · ×1 files · ×1 uses

```ts
export async function reviewFindingsExport({ from }: { from?: string } = {}): Promise<ReviewFindingsExport>
```

`from`: ISO; the findings of the reviews `figures.export` answers for it, by default all.

**`reviewTextsExport`** · `packages/agent-factory/src/stats/reviews-export.ts:86-98` · function · ×1 files · ×1 uses

```ts
export async function reviewTextsExport({ ids }: { ids: string[] }): Promise<ReviewTextsExport>
```

`ids`: of reviews as `figures.export` gives them; an unknown one and one of a review marked `unchanged` have no row.

**`roundsOf`** · `packages/agent-factory/src/stats/insights-specs.ts:43-47` · function · ×1 files · ×1 uses

```ts
export function roundsOf(wave: InsightWave, taskId: string): number
```

The task's rounds from its coder or documenter row; 0 without one.

**`toolFailureText`** · `packages/agent-factory/src/stats/plan-report.ts:217-220` · function · ×1 files · ×1 uses

```ts
export function toolFailureText(summary: ToolFailureSummary): string
```

**`waveDecisions`** · `packages/agent-factory/src/stats/plan-report.ts:650-653` · function · ×1 files · ×1 uses

```ts
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]>
```

The decisions of the wave's own contract, every `decisions` fact of it.

**`waveReport`** · `packages/agent-factory/src/stats/plan-report.ts:133-181` · function · ×1 files · ×1 uses

```ts
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[]): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null; look: WaveLook }>
```

The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's shared read.
