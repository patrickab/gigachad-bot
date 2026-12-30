# `packages/agent-factory/src/base/run-facts.ts`

Records and reads the measurements of factory runs: launches, context sizes, gates, waits and machine use.

Statistics about cost, time, prompt size and machine load need facts that are gone once a run is over. Factory processes append them here as they happen, and the statistics read them back per wave or for all waves; the core budget reads the recent commands to size its bookings. The file also owns the log of failed tool calls, where its own failed writes are reported.

Consumes:
- Facts handed in by the launching, gating, planning and measuring code
- The factory home and the memory store root for its files

Provides:
- A writer that never throws: a failed write becomes a tool failure of the factory and the caller goes on
- A reader that joins prompt parts, prices and the last usage reading to the launch they belong to
- The rules of which launch a usage reading belongs to, which roles work on one task and which task an agent's handle names
- Of each part of an agent's first context its name, kind and size, not its text
- The fact of one turn of a wave's orchestrator (why it was woken, how it ended, its usage, whether it acted), read back in the order recorded
- The fact of how one agent turn's hand-over ended: its path (JSON text or tool call), outcome and refused calls
- Cheap readers of commands alone, bounded by bytes per file: the recent ones of all scopes, or those of one wave or of the work outside waves
- The name of this machine, put on every fact written
- Whom a session's last launch works for: wave, plan, task id and agent
- The folder of the facts on what commands, agents and the machine cost

Invariants:
- A launch is recorded before its agent process starts, else the session's later facts go to the unscoped file and are never joined in a wave's read
- One fact is one append of one line, so concurrent processes do not interleave
- The fact files are append-only; the file naming a session's wave is replaced at each launch for a wave
- The kinds `command`, `agent_usage` and `machine_sample` lie under `machine/`, never in the `waves/`, `plans/` or `unscoped.jsonl` beside it

State:
- `<factory home>/run-facts/`: `waves/`, `plans/`, `unscoped.jsonl` and `sessions/` (the wave of a session's latest launch)
- `<factory home>/run-facts/machine/`: `waves/` and `unscoped.jsonl` (commands, agent usage readings), `samples/` (one file per UTC day)
- `tool-failures.jsonl` in the factory home, or in the `run` folder of a plan's store

Facts:
- Both command readers take only the last 2 MiB of each file: older commands of a larger file are left out
- Prices, prompt parts, context changes and usage readings follow the wave recorded for their session, not one the caller names
- An addition or reading joins the latest launch at or before its own time; times are compared as strings, so all must have the same ISO format
- Machine samples are read only for an asked time window, whatever the scope; without one the list is empty
- A wave counts as covered only when its own `wave` fact was recorded
- A line of an unknown fact kind is skipped, among them the merge facts that are no longer recorded
- A stored line is read as it is: a field added to a fact must be optional, since older lines lack it; a missing machine name means unknown
- Plan ids contain a slash, so plan files lie in subfolders
- A task is named by its id in an agent's launch but by its wave key in a gate fact, there by its id only outside a wave

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/store.ts`](store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/base/machine-sampler-runner.ts`](machine-sampler-runner.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](../pool/core-sizes.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](../stats/figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](../stats/insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](../stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-hand-overs.ts`](../stats/insights-hand-overs.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](../stats/insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](../stats/insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](../stats/insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](../stats/insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-standstills.ts`](../stats/insights-standstills.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](../stats/insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/insights-test-kit.ts`](../stats/insights-test-kit.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/gate-progress.ts`](../task/gate-progress.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordRunFact`](#interface-recordRunFact) | function | ×16 | ×19 | Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on. | `packages/agent-factory/src/base/run-facts.ts:279-285` |
| [`RunFacts`](#interface-RunFacts) | type | ×15 | ×28 |  | `packages/agent-factory/src/base/run-facts.ts:117-134` |
| [`LaunchFact`](#interface-LaunchFact) | type | ×6 | ×16 |  | `packages/agent-factory/src/base/run-facts.ts:38-47` |
| [`GateFact`](#interface-GateFact) | type | ×5 | ×18 |  | `packages/agent-factory/src/base/run-facts.ts:61-73` |
| [`RuntimeSpan`](#interface-RuntimeSpan) | type | ×5 | ×9 |  | `packages/agent-factory/src/base/run-facts.ts:55-59` |
| [`appendToolFailure`](#interface-appendToolFailure) | function | ×5 | ×5 |  | `packages/agent-factory/src/base/run-facts.ts:188-192` |
| [`readRunFacts`](#interface-readRunFacts) | function | ×5 | ×6 | The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context… | `packages/agent-factory/src/base/run-facts.ts:379-395` |
| [`HandOverFact`](#interface-HandOverFact) | type | ×4 | ×13 | How one opened turn's hand-over ended (contract hand-over-build). | `packages/agent-factory/src/base/run-facts.ts:93-106` |
| [`isTaskRole`](#interface-isTaskRole) | function | ×4 | ×5 | Whether an agent of `role` works on one task. | `packages/agent-factory/src/base/run-facts.ts:206-208` |
| [`TimeWindow`](#interface-TimeWindow) | type | ×3 | ×21 | ISO times; `from` belongs to it, `to` does not. | `packages/agent-factory/src/base/run-facts.ts:137` |
| [`readCommands`](#interface-readCommands) | function | ×3 | ×3 | The recorded commands of wave `wave`, null: of the work outside waves. Empty without a record. | `packages/agent-factory/src/base/run-facts.ts:361-363` |
| [`AgentReading`](#interface-AgentReading) | type | ×2 | ×2 | What an agent's processes used from the start of this launch of `session` until `at`; a later reading replaces it.… | `packages/agent-factory/src/base/run-facts.ts:53` |
| [`OrchestratorTurnFact`](#interface-OrchestratorTurnFact) | type | ×2 | ×4 | One launched turn of a wave's orchestrator, its changelog entry included. | `packages/agent-factory/src/base/run-facts.ts:78-90` |
| [`PromptPart`](#interface-PromptPart) | type | ×2 | ×2 | A part of an agent's first context: what it is and its size. | `packages/agent-factory/src/base/run-facts.ts:35` |
| [`logFailedWrite`](#interface-logFailedWrite) | function | ×2 | ×2 | Reports that `tool` could not write its `action` line; never throws. | `packages/agent-factory/src/base/run-facts.ts:195-201` |
| [`machineFactsDir`](#interface-machineFactsDir) | constant | ×2 | ×6 |  | `packages/agent-factory/src/base/run-facts.ts:161` |
| [`readRecentCommands`](#interface-readRecentCommands) | function | ×2 | ×2 | The commands of all scopes that ended since `sinceMs`, read only from the ends of the files written since then. | `packages/agent-factory/src/base/run-facts.ts:353-358` |
| [`readingsByLaunch`](#interface-readingsByLaunch) | function | ×2 | ×2 | Each launch's readings, oldest first: a reading belongs to the latest launch of its session at or before it. | `packages/agent-factory/src/base/run-facts.ts:224-229` |
| [`PlanSpecInputs`](#interface-PlanSpecInputs) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/run-facts.ts:108-112` |
| [`SpanKind`](#interface-SpanKind) | type | ×1 | ×1 | agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a… | `packages/agent-factory/src/base/run-facts.ts:29` |
| [`TokenPrices`](#interface-TokenPrices) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/run-facts.ts:36` |
| [`handleTask`](#interface-handleTask) | function | ×1 | ×1 | The task a coder's or documenter's handle (`&lt;role>:&lt;task id>`) names; null for any other agent. | `packages/agent-factory/src/base/run-facts.ts:211-213` |
| [`launchedSubject`](#interface-launchedSubject) | function | ×1 | ×1 | Whom the last recorded launch of `session` works for, its task by id; null: no factory agent. | `packages/agent-factory/src/base/run-facts.ts:244-251` |
| [`machineName`](#interface-machineName) | function | ×1 | ×1 | The name of this machine on every fact it writes. | `packages/agent-factory/src/base/run-facts.ts:170-172` |
| [`toolFailureLog`](#interface-toolFailureLog) | function | ×1 | ×1 | The tool failures of the plan store `store`, or with null of the factory home. | `packages/agent-factory/src/base/run-facts.ts:184-186` |
| [`utcDay`](#interface-utcDay) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/run-facts.ts:167` |
| [`ContextChange`](#interface-ContextChange) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:115` |
| [`ProviderEvent`](#interface-ProviderEvent) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:75` |
| [`RunFactInput`](#interface-RunFactInput) | type | ×0 | ×0 | One fact to record; `fact` names its kind (the facts' own `kind` fields are taken), `machine` defaults to this one. | `packages/agent-factory/src/base/run-facts.ts:143-158` |
| [`WaveFact`](#interface-WaveFact) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:114` |

<a id="interface-recordRunFact"></a>

**`recordRunFact`** · `packages/agent-factory/src/base/run-facts.ts:279-285` · function · ×16 files · ×19 uses

```ts
export async function recordRunFact(input: RunFactInput): Promise<void>
```

Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on.

<a id="interface-RunFacts"></a>

**`RunFacts`** · `packages/agent-factory/src/base/run-facts.ts:117-134` · type · ×15 files · ×28 uses

```ts
export type RunFacts
```

<a id="interface-LaunchFact"></a>

**`LaunchFact`** · `packages/agent-factory/src/base/run-facts.ts:38-47` · type · ×6 files · ×16 uses

```ts
export type LaunchFact
```

<a id="interface-GateFact"></a>

**`GateFact`** · `packages/agent-factory/src/base/run-facts.ts:61-73` · type · ×5 files · ×18 uses

```ts
export type GateFact
```

<a id="interface-RuntimeSpan"></a>

**`RuntimeSpan`** · `packages/agent-factory/src/base/run-facts.ts:55-59` · type · ×5 files · ×9 uses

```ts
export type RuntimeSpan
```

<a id="interface-appendToolFailure"></a>

**`appendToolFailure`** · `packages/agent-factory/src/base/run-facts.ts:188-192` · function · ×5 files · ×5 uses

```ts
export async function appendToolFailure(store: string | null, failure: { tool: string; action: string; error: string; agent: string }, by: string): Promise<void>
```

<a id="interface-readRunFacts"></a>

**`readRunFacts`** · `packages/agent-factory/src/base/run-facts.ts:379-395` · function · ×5 files · ×6 uses

```ts
export async function readRunFacts(scope: { wave: string } | "all", options: { samples?: TimeWindow } = {}): Promise<RunFacts>
```

The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context
changes) or of every wave, with the machine samples of `options.samples`.
An empty store answers empty lists; a record file that exists but cannot be read throws.

<a id="interface-HandOverFact"></a>

**`HandOverFact`** · `packages/agent-factory/src/base/run-facts.ts:93-106` · type · ×4 files · ×13 uses

```ts
export type HandOverFact
```

How one opened turn's hand-over ended (contract hand-over-build).

<a id="interface-isTaskRole"></a>

**`isTaskRole`** · `packages/agent-factory/src/base/run-facts.ts:206-208` · function · ×4 files · ×5 uses

```ts
export function isTaskRole(role: string): boolean
```

Whether an agent of `role` works on one task.

<a id="interface-TimeWindow"></a>

**`TimeWindow`** · `packages/agent-factory/src/base/run-facts.ts:137` · type · ×3 files · ×21 uses

```ts
export type TimeWindow
```

ISO times; `from` belongs to it, `to` does not.

<a id="interface-readCommands"></a>

**`readCommands`** · `packages/agent-factory/src/base/run-facts.ts:361-363` · function · ×3 files · ×3 uses

```ts
export async function readCommands(wave: string | null): Promise<CommandFact[]>
```

The recorded commands of wave `wave`, null: of the work outside waves. Empty without a record.

<a id="interface-AgentReading"></a>

**`AgentReading`** · `packages/agent-factory/src/base/run-facts.ts:53` · type · ×2 files · ×2 uses

```ts
export type AgentReading
```

What an agent's processes used from the start of this launch of `session` until `at`; a later reading replaces it.
`firstRequestMs`: from the launch to the agent's first model request; null while it made none, absent in older readings.

<a id="interface-OrchestratorTurnFact"></a>

**`OrchestratorTurnFact`** · `packages/agent-factory/src/base/run-facts.ts:78-90` · type · ×2 files · ×4 uses

```ts
export type OrchestratorTurnFact
```

One launched turn of a wave's orchestrator, its changelog entry included.

<a id="interface-PromptPart"></a>

**`PromptPart`** · `packages/agent-factory/src/base/run-facts.ts:35` · type · ×2 files · ×2 uses

```ts
export type PromptPart
```

A part of an agent's first context: what it is and its size.

<a id="interface-logFailedWrite"></a>

**`logFailedWrite`** · `packages/agent-factory/src/base/run-facts.ts:195-201` · function · ×2 files · ×2 uses

```ts
export async function logFailedWrite(tool: string, action: string, error: unknown): Promise<void>
```

Reports that `tool` could not write its `action` line; never throws.

<a id="interface-machineFactsDir"></a>

**`machineFactsDir`** · `packages/agent-factory/src/base/run-facts.ts:161` · constant · ×2 files · ×6 uses

```ts
export const machineFactsDir
```

<a id="interface-readRecentCommands"></a>

**`readRecentCommands`** · `packages/agent-factory/src/base/run-facts.ts:353-358` · function · ×2 files · ×2 uses

```ts
export async function readRecentCommands(sinceMs: number): Promise<CommandFact[]>
```

The commands of all scopes that ended since `sinceMs`, read only from the ends of the files written since then.

<a id="interface-readingsByLaunch"></a>

**`readingsByLaunch`** · `packages/agent-factory/src/base/run-facts.ts:224-229` · function · ×2 files · ×2 uses

```ts
export function readingsByLaunch(launches: readonly LaunchFact[], readings: readonly AgentReading[]): Map<LaunchFact, AgentReading[]>
```

Each launch's readings, oldest first: a reading belongs to the latest launch of its session at or before it.

<a id="interface-PlanSpecInputs"></a>

**`PlanSpecInputs`** · `packages/agent-factory/src/base/run-facts.ts:108-112` · type · ×1 files · ×2 uses

```ts
export type PlanSpecInputs
```

<a id="interface-SpanKind"></a>

**`SpanKind`** · `packages/agent-factory/src/base/run-facts.ts:29` · type · ×1 files · ×1 uses

```ts
export type SpanKind
```

agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a question; landing: a wave's landing, gates excluded.

<a id="interface-TokenPrices"></a>

**`TokenPrices`** · `packages/agent-factory/src/base/run-facts.ts:36` · type · ×1 files · ×1 uses

```ts
export type TokenPrices
```

<a id="interface-handleTask"></a>

**`handleTask`** · `packages/agent-factory/src/base/run-facts.ts:211-213` · function · ×1 files · ×1 uses

```ts
export function handleTask({ agent, role }: Pick<LaunchFact, "agent" | "role">): string | null
```

The task a coder's or documenter's handle (`<role>:<task id>`) names; null for any other agent.

<a id="interface-launchedSubject"></a>

**`launchedSubject`** · `packages/agent-factory/src/base/run-facts.ts:244-251` · function · ×1 files · ×1 uses

```ts
export async function launchedSubject(session: string): Promise<UsageSubject | null>
```

Whom the last recorded launch of `session` works for, its task by id; null: no factory agent.

<a id="interface-machineName"></a>

**`machineName`** · `packages/agent-factory/src/base/run-facts.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function machineName(): string
```

The name of this machine on every fact it writes.

<a id="interface-toolFailureLog"></a>

**`toolFailureLog`** · `packages/agent-factory/src/base/run-facts.ts:184-186` · function · ×1 files · ×1 uses

```ts
export function toolFailureLog(store: string | null)
```

The tool failures of the plan store `store`, or with null of the factory home.

<a id="interface-utcDay"></a>

**`utcDay`** · `packages/agent-factory/src/base/run-facts.ts:167` · constant · ×1 files · ×1 uses

```ts
export const utcDay
```

<a id="interface-ContextChange"></a>

**`ContextChange`** · `packages/agent-factory/src/base/run-facts.ts:115` · type · ×0 files · ×0 uses

```ts
export type ContextChange
```

<a id="interface-ProviderEvent"></a>

**`ProviderEvent`** · `packages/agent-factory/src/base/run-facts.ts:75` · type · ×0 files · ×0 uses

```ts
export type ProviderEvent
```

<a id="interface-RunFactInput"></a>

**`RunFactInput`** · `packages/agent-factory/src/base/run-facts.ts:143-158` · type · ×0 files · ×0 uses

```ts
export type RunFactInput
```

One fact to record; `fact` names its kind (the facts' own `kind` fields are taken), `machine` defaults to this one.

<a id="interface-WaveFact"></a>

**`WaveFact`** · `packages/agent-factory/src/base/run-facts.ts:114` · type · ×0 files · ×0 uses

```ts
export type WaveFact
```
