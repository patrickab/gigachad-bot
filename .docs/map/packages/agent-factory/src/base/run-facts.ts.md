# `packages/agent-factory/src/base/run-facts.ts`

Records and reads the measurements of factory runs: launches, prompts, gates, waits, merges and machine use.

Statistics about cost, time, prompt size and machine load need facts that are gone once a run is over. Factory processes append them here as they happen, and the statistics read them back per wave or for all waves; the core budget reads the recent commands to size its bookings. The file also owns the log of failed tool calls, where its own failed writes are reported.

Consumes:
- Facts handed in by the launching, gating, merging, planning and measuring code
- The factory home and the memory store root for its files

Provides:
- A writer that never throws: a failed write becomes a tool failure of the factory and the caller goes on
- A reader that joins prompt parts, prices and the last usage reading to the launch they belong to
- A cheap reader of the recent commands alone, bounded by file time and by bytes per file
- Prompt texts stored once each, found by their sha256 hash
- The name of this machine, put on every fact written
- Whom a session's last launch works for: wave, plan, task id and agent

Invariants:
- A launch is recorded before its agent process starts, else the session's later facts go to the unscoped file and are never joined in a wave's read
- One fact is one append of one line, so concurrent processes do not interleave
- Files are append-only
- A new fact kind never goes into `waves/`, `plans/` or `unscoped.jsonl`: the release before throws on a kind it does not know, so a rollback would break its reads

State:
- `<factory home>/run-facts/`: `waves/`, `plans/`, `unscoped.jsonl`, `sessions/` (the wave of a session's latest launch) and `texts/`
- `<factory home>/run-facts/machine/`: `waves/` and `unscoped.jsonl` (commands, agent usage readings), `samples/` (one file per UTC day)
- `tool-failures.jsonl` in the factory home, or in the `run` folder of a plan's store

Facts:
- The recent-commands read takes only the last 2 MiB of each file: older commands of a larger file are left out even inside the asked time
- Prices, prompt parts, context changes and usage readings follow the wave recorded for their session, not one the caller names
- An addition or reading joins the latest launch at or before its own time; times are compared as strings, so all must have the same ISO format
- Machine samples are read only for an asked time window, whatever the scope; without one the list is empty
- A wave counts as covered only when its own `wave` fact was recorded
- A line of an unknown fact kind is skipped
- A stored line is read as it is: a field added to a fact must be optional, since older lines lack it; a missing machine name means unknown
- Plan ids contain a slash, so plan files lie in subfolders
- A task is named by its id in an agent's launch but by its wave key in a gate fact

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](../pi/factory-agent.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](../stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](../stats/insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](../stats/insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](../stats/insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](../stats/tool-failures.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordRunFact`](#interface-recordRunFact) | function | ×11 | ×14 | Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on. | `packages/agent-factory/src/base/run-facts.ts:196-202` |
| [`RunFacts`](#interface-RunFacts) | type | ×6 | ×8 |  | `packages/agent-factory/src/base/run-facts.ts:61-71` |
| [`appendToolFailure`](#interface-appendToolFailure) | function | ×3 | ×3 |  | `packages/agent-factory/src/base/run-facts.ts:119-123` |
| [`GateFact`](#interface-GateFact) | type | ×2 | ×9 |  | `packages/agent-factory/src/base/run-facts.ts:40-47` |
| [`LaunchFact`](#interface-LaunchFact) | type | ×2 | ×4 |  | `packages/agent-factory/src/base/run-facts.ts:29-36` |
| [`PromptPartInput`](#interface-PromptPartInput) | type | ×2 | ×2 | A part of an agent's first context as its writer has it; the store keeps its text once by hash. | `packages/agent-factory/src/base/run-facts.ts:74` |
| [`MergeFact`](#interface-MergeFact) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/run-facts.ts:57` |
| [`PlanSpecInputs`](#interface-PlanSpecInputs) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/run-facts.ts:51-55` |
| [`RuntimeSpan`](#interface-RuntimeSpan) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/run-facts.ts:38` |
| [`SpanKind`](#interface-SpanKind) | type | ×1 | ×1 | agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a… | `packages/agent-factory/src/base/run-facts.ts:24` |
| [`readRunFacts`](#interface-readRunFacts) | function | ×1 | ×2 | The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context… | `packages/agent-factory/src/base/run-facts.ts:260-269` |
| [`storeText`](#interface-storeText) | function | ×1 | ×1 | Stores `value` once per sha256 hash and answers the hash; a failed write is logged, the hash still answered. | `packages/agent-factory/src/base/run-facts.ts:152-159` |
| [`toolFailureLog`](#interface-toolFailureLog) | function | ×1 | ×1 | The tool failures of the plan store `store`, or with null of the factory home. | `packages/agent-factory/src/base/run-facts.ts:115-117` |
| [`ContextChange`](#interface-ContextChange) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:59` |
| [`PromptPart`](#interface-PromptPart) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:26` |
| [`ProviderEvent`](#interface-ProviderEvent) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:49` |
| [`RunFactInput`](#interface-RunFactInput) | type | ×0 | ×0 | One fact to record; `fact` names its kind (the facts' own `kind` fields are taken). | `packages/agent-factory/src/base/run-facts.ts:79-89` |
| [`TokenPrices`](#interface-TokenPrices) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:27` |
| [`WaveFact`](#interface-WaveFact) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:58` |
| [`readPromptText`](#interface-readPromptText) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/run-facts.ts:161-163` |

<a id="interface-recordRunFact"></a>

**`recordRunFact`** · `packages/agent-factory/src/base/run-facts.ts:196-202` · function · ×11 files · ×14 uses

```ts
export async function recordRunFact(input: RunFactInput): Promise<void>
```

Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on.

<a id="interface-RunFacts"></a>

**`RunFacts`** · `packages/agent-factory/src/base/run-facts.ts:61-71` · type · ×6 files · ×8 uses

```ts
export type RunFacts
```

<a id="interface-appendToolFailure"></a>

**`appendToolFailure`** · `packages/agent-factory/src/base/run-facts.ts:119-123` · function · ×3 files · ×3 uses

```ts
export async function appendToolFailure(store: string | null, failure: { tool: string; action: string; error: string; agent: string }, by: string): Promise<void>
```

<a id="interface-GateFact"></a>

**`GateFact`** · `packages/agent-factory/src/base/run-facts.ts:40-47` · type · ×2 files · ×9 uses

```ts
export type GateFact
```

<a id="interface-LaunchFact"></a>

**`LaunchFact`** · `packages/agent-factory/src/base/run-facts.ts:29-36` · type · ×2 files · ×4 uses

```ts
export type LaunchFact
```

<a id="interface-PromptPartInput"></a>

**`PromptPartInput`** · `packages/agent-factory/src/base/run-facts.ts:74` · type · ×2 files · ×2 uses

```ts
export type PromptPartInput
```

A part of an agent's first context as its writer has it; the store keeps its text once by hash.

<a id="interface-MergeFact"></a>

**`MergeFact`** · `packages/agent-factory/src/base/run-facts.ts:57` · type · ×1 files · ×1 uses

```ts
export type MergeFact
```

<a id="interface-PlanSpecInputs"></a>

**`PlanSpecInputs`** · `packages/agent-factory/src/base/run-facts.ts:51-55` · type · ×1 files · ×2 uses

```ts
export type PlanSpecInputs
```

<a id="interface-RuntimeSpan"></a>

**`RuntimeSpan`** · `packages/agent-factory/src/base/run-facts.ts:38` · type · ×1 files · ×2 uses

```ts
export type RuntimeSpan
```

<a id="interface-SpanKind"></a>

**`SpanKind`** · `packages/agent-factory/src/base/run-facts.ts:24` · type · ×1 files · ×1 uses

```ts
export type SpanKind
```

agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a question; landing: a wave's landing, gates excluded.

<a id="interface-readRunFacts"></a>

**`readRunFacts`** · `packages/agent-factory/src/base/run-facts.ts:260-269` · function · ×1 files · ×2 uses

```ts
export async function readRunFacts(scope: { wave: string } | "all"): Promise<RunFacts>
```

The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context
changes) or of every wave.
An empty store answers empty lists; a record file that exists but cannot be read throws.

<a id="interface-storeText"></a>

**`storeText`** · `packages/agent-factory/src/base/run-facts.ts:152-159` · function · ×1 files · ×1 uses

```ts
export async function storeText(value: string): Promise<string>
```

Stores `value` once per sha256 hash and answers the hash; a failed write is logged, the hash still answered.

<a id="interface-toolFailureLog"></a>

**`toolFailureLog`** · `packages/agent-factory/src/base/run-facts.ts:115-117` · function · ×1 files · ×1 uses

```ts
export function toolFailureLog(store: string | null)
```

The tool failures of the plan store `store`, or with null of the factory home.

<a id="interface-ContextChange"></a>

**`ContextChange`** · `packages/agent-factory/src/base/run-facts.ts:59` · type · ×0 files · ×0 uses

```ts
export type ContextChange
```

<a id="interface-PromptPart"></a>

**`PromptPart`** · `packages/agent-factory/src/base/run-facts.ts:26` · type · ×0 files · ×0 uses

```ts
export type PromptPart
```

<a id="interface-ProviderEvent"></a>

**`ProviderEvent`** · `packages/agent-factory/src/base/run-facts.ts:49` · type · ×0 files · ×0 uses

```ts
export type ProviderEvent
```

<a id="interface-RunFactInput"></a>

**`RunFactInput`** · `packages/agent-factory/src/base/run-facts.ts:79-89` · type · ×0 files · ×0 uses

```ts
export type RunFactInput
```

One fact to record; `fact` names its kind (the facts' own `kind` fields are taken).

<a id="interface-TokenPrices"></a>

**`TokenPrices`** · `packages/agent-factory/src/base/run-facts.ts:27` · type · ×0 files · ×0 uses

```ts
export type TokenPrices
```

<a id="interface-WaveFact"></a>

**`WaveFact`** · `packages/agent-factory/src/base/run-facts.ts:58` · type · ×0 files · ×0 uses

```ts
export type WaveFact
```

<a id="interface-readPromptText"></a>

**`readPromptText`** · `packages/agent-factory/src/base/run-facts.ts:161-163` · function · ×0 files · ×0 uses

```ts
export async function readPromptText(hash: string): Promise<string | null>
```
