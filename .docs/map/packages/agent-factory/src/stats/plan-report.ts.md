# `packages/agent-factory/src/stats/plan-report.ts`

Builds a plan's report: cost, time and reviews per wave and task, with failures, machine use and a closing summary.

The same numbers serve the read-only report action and the report document in the plan's store. The document is rewritten when a wave of the plan merges and when the plan lands, and holds the details that the short landing card only counts.

Consumes:
- Wave files, task records and kept runs of the plan; the costs of agents' runs come from agents/metrics.ts, the extra cost of cold resumes from their log
- The plan's logs of map use, cold resumes and tool failures, its points and contract decisions
- The findings reported for each wave, read through views/wave-answers.ts from the log of the wave's repository
- The session that declared the plan and those that declared its waves, which tell the plan's supervisor failures from foreign ones
- The recorded run facts of all waves, and the statistics answer's pure core, which computes the machine section and where each task's time went
- Git history of the wave's merge, to find added `scripts/migrate-*.ts` files
- The rule of wave/finding-rulings.ts for when a review counts as an approval

Provides:
- The figures of `plans.report`, which writes nothing
- `run/report.md` in the plan's store
- A wave's closing notes and contract decisions for other views

Invariants:
- The figures that the action and the document share are collected in one function (`planFigures`); the action adds only what it alone answers
- Costs stay unrounded dollars and null when unknown; only the text formats them
- The machine section and the split of task times come from the statistics answer's core over the plan's own facts; times by state come from each wave's look, approval to merge is computed here
- The document is written under a lock per plan store and rebuilt whole from state each time

State:
- `run/report.md` and the map report in the plan's store

Facts:
- The map section counts directory deliveries, reads and writes only, not file views or test directories; a plan with no such line has no map section
- The time from approval to merge starts at the task's last review that counts as an approval, so a rejection whose rejecting findings were waived counts from the ruling; without one it starts at the task's last pass
- Only writing the document scans for new cold resumes, before the figures are collected; the action shows what is already logged
- The factory home's log holds the supervisor failures of every Pi session on the machine; a plan gets those of the sessions that declared it or a wave of it, between its first wave start and last wave end
- Failures of a session that steered the plan but declared neither it nor a wave are not counted
- Machine figures run from the first wave's start to the landing, or now; a launch last read or a command ended before that start, such as the architect's, is outside them
- Commands and launches are the plan's own, but pressure samples are of the whole machine, whatever else ran on it
- A plan without a launch or command recorded with a machine has null machine figures, even when samples exist for its window
- Probes (lookups that fail normally) are counted apart from failures
- An unreadable map-use log fails the report and names the file, while a failed migration lookup becomes a line in the summary
- A wave's last closing event states its lists whole, so earlier ones are ignored; decisions are not in it but in the wave's contract, and each distinct text is listed once
- The plan's architect and scouts belong to no wave, so `plans.report` adds their cost once beside the waves; the document shows neither that cost nor a plan total

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/detail-text.ts`](../detail-text.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](../wave/finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writePlanReport`](#interface-writePlanReport) | function | ×2 | ×2 | Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that… | `packages/agent-factory/src/stats/plan-report.ts:580-591` |
| [`coldResumeText`](#interface-coldResumeText) | function | ×1 | ×1 | Each role's cold resumes and their extra cost. | `packages/agent-factory/src/stats/plan-report.ts:248-250` |
| [`orchestratorClosing`](#interface-orchestratorClosing) | function | ×1 | ×1 | The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is []. | `packages/agent-factory/src/stats/plan-report.ts:596-600` |
| [`planReport`](#interface-planReport) | function | ×1 | ×1 | Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing. | `packages/agent-factory/src/stats/plan-report.ts:366-407` |
| [`toolFailureText`](#interface-toolFailureText) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/plan-report.ts:217-220` |
| [`waveDecisions`](#interface-waveDecisions) | function | ×1 | ×1 | The decisions of the wave's own contract, every `decisions` fact of it. | `packages/agent-factory/src/stats/plan-report.ts:655-658` |
| [`waveReport`](#interface-waveReport) | function | ×1 | ×1 | The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's… | `packages/agent-factory/src/stats/plan-report.ts:133-181` |
| [`ColdResumeSummary`](#interface-ColdResumeSummary) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:237` |
| [`PlanMachine`](#interface-PlanMachine) | type | ×0 | ×0 | What the plan cost the machine within `from` and `to`, and where the time of its started tasks went. | `packages/agent-factory/src/stats/plan-report.ts:298` |
| [`TaskReport`](#interface-TaskReport) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:56-72` |
| [`ToolFailureSummary`](#interface-ToolFailureSummary) | type | ×0 | ×0 | `failures` (oldest first) and `count` leave out probes, `probes` counts them. | `packages/agent-factory/src/stats/plan-report.ts:189` |
| [`WaveReport`](#interface-WaveReport) | type | ×0 | ×0 |  | `packages/agent-factory/src/stats/plan-report.ts:74-98` |
| [`WaveWindow`](#interface-WaveWindow) | type | ×0 | ×0 | When a wave ran: null before it started, `ended` null until it ends. | `packages/agent-factory/src/stats/plan-report.ts:184` |

<a id="interface-writePlanReport"></a>

**`writePlanReport`** · `packages/agent-factory/src/stats/plan-report.ts:580-591` · function · ×2 files · ×2 uses

```ts
export async function writePlanReport(store: string): Promise<void>
```

Rewrites `run/report.md` of the plan's store from its plan state and the state of its waves; nothing for a store that is no plan.

<a id="interface-coldResumeText"></a>

**`coldResumeText`** · `packages/agent-factory/src/stats/plan-report.ts:248-250` · function · ×1 files · ×1 uses

```ts
export function coldResumeText(summary: ColdResumeSummary): string
```

Each role's cold resumes and their extra cost.

<a id="interface-orchestratorClosing"></a>

**`orchestratorClosing`** · `packages/agent-factory/src/stats/plan-report.ts:596-600` · function · ×1 files · ×1 uses

```ts
export function orchestratorClosing(wave: WaveFile): OrchestratorClosing
```

The wave's closing: its last `orchestrated` event restates it whole; a field it lacks is [].

<a id="interface-planReport"></a>

**`planReport`** · `packages/agent-factory/src/stats/plan-report.ts:366-407` · function · ×1 files · ×1 uses

```ts
export async function planReport(store: string)
```

Read-only numbers of every wave and task of the plan, from what `waves.get` and `tasks.get` compute; writes nothing.

<a id="interface-toolFailureText"></a>

**`toolFailureText`** · `packages/agent-factory/src/stats/plan-report.ts:217-220` · function · ×1 files · ×1 uses

```ts
export function toolFailureText(summary: ToolFailureSummary): string
```

<a id="interface-waveDecisions"></a>

**`waveDecisions`** · `packages/agent-factory/src/stats/plan-report.ts:655-658` · function · ×1 files · ×1 uses

```ts
export async function waveDecisions(store: string, wave: WaveFile): Promise<string[]>
```

The decisions of the wave's own contract, every `decisions` fact of it.

<a id="interface-waveReport"></a>

**`waveReport`** · `packages/agent-factory/src/stats/plan-report.ts:133-181` · function · ×1 files · ×1 uses

```ts
export async function waveReport({ declaration, fold }: WaveFile, all: readonly WaveFile[]): Promise<{ report: WaveReport; runs: AgentRun[]; window: WaveWindow; orchestratorReads: number | null; look: WaveLook }>
```

The numbers of `wave`, its agents' runs (a final wave's kept ones) and the look they come from; `all`: a listing's shared read.

<a id="interface-ColdResumeSummary"></a>

**`ColdResumeSummary`** · `packages/agent-factory/src/stats/plan-report.ts:237` · type · ×0 files · ×0 uses

```ts
export type ColdResumeSummary
```

<a id="interface-PlanMachine"></a>

**`PlanMachine`** · `packages/agent-factory/src/stats/plan-report.ts:298` · type · ×0 files · ×0 uses

```ts
export type PlanMachine
```

What the plan cost the machine within `from` and `to`, and where the time of its started tasks went.

<a id="interface-TaskReport"></a>

**`TaskReport`** · `packages/agent-factory/src/stats/plan-report.ts:56-72` · type · ×0 files · ×0 uses

```ts
export type TaskReport
```

<a id="interface-ToolFailureSummary"></a>

**`ToolFailureSummary`** · `packages/agent-factory/src/stats/plan-report.ts:189` · type · ×0 files · ×0 uses

```ts
export type ToolFailureSummary
```

`failures` (oldest first) and `count` leave out probes, `probes` counts them.

<a id="interface-WaveReport"></a>

**`WaveReport`** · `packages/agent-factory/src/stats/plan-report.ts:74-98` · type · ×0 files · ×0 uses

```ts
export type WaveReport
```

<a id="interface-WaveWindow"></a>

**`WaveWindow`** · `packages/agent-factory/src/stats/plan-report.ts:184` · type · ×0 files · ×0 uses

```ts
export type WaveWindow
```

When a wave ran: null before it started, `ended` null until it ends.
