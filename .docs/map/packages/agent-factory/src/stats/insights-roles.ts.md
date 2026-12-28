# `packages/agent-factory/src/stats/insights-roles.ts`

Computes the factory's statistics per agent role: context cost, tool input, coordination overhead and waiting.

These figures show where tokens, money and time go between the agents that write code and those that coordinate them, how much really runs in parallel, and what holds the launches up. A wave is one batch of tasks that the factory builds and merges together.

Consumes:
- The waves' tables with one row per agent, as insights.ts passes them
- The launch facts, for what an agent's starting context is made of
- The slot_wait spans of the run facts, for how long launches waited for a work folder

Provides:
- Token use, cache share and launch composition per role
- Each tool's share of the tool result tokens a role reads
- Cost and output share of the orchestrator and scouts, and each wave's time to its first task; a plan's architect and own scouts have no row in the waves' tables, so the share leaves them out
- Agent time over wall time per wave, and per role the agents with the highest waiting share
- Waits for a folder per role, and for reading roles how full the reading folders were against their cap

Invariants:
- An unknown cost or time is null, never 0, but the token and output sums, and with them the output share, count a row without figures as 0; tool input and waiting leave out a role without the figures they need
- Launch facts count only for waves that are both in scope and covered by the run facts; folder waits need only a wave in scope

Facts:
- A running wave's wall time runs to the time of the answer
- Time to the first task comes from the orchestrator's row, so it is unknown when that row lacks it
- A folder wait's role is the part of the span's agent handle before the first colon; spans without folders leave peak and cap null
- The folder cap is the one of the wait that ended last, the peak the highest of all waits, so a peak can come from a time with another cap

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parallelismOf`](#interface-parallelismOf) | function | ×2 | ×2 | Per wave, its rows' known agent time over its wall time (a live wave's runs to `at`), with the box over the known… | `packages/agent-factory/src/stats/insights-roles.ts:58-61` |
| [`contextOf`](#interface-contextOf) | function | ×1 | ×1 | Context cost per role: tokens of its rows with figures, launch composition of its launches in covered scope waves. | `packages/agent-factory/src/stats/insights-roles.ts:21-25` |
| [`folderWaitsOf`](#interface-folderWaitsOf) | function | ×1 | ×1 | Per role, how long its launches waited for their folder and, for a reading role, how full the reading folders were. | `packages/agent-factory/src/stats/insights-roles.ts:80-85` |
| [`launchComposition`](#interface-launchComposition) | function | ×1 | ×1 | What the first contexts of `launches` were made of, summed. | `packages/agent-factory/src/stats/insights-roles.ts:132-138` |
| [`overheadOf`](#interface-overheadOf) | function | ×1 | ×1 | Cost and output of the orchestrating roles against every row, and each wave's time to its first task. | `packages/agent-factory/src/stats/insights-roles.ts:42-55` |
| [`toolInputOf`](#interface-toolInputOf) | function | ×1 | ×1 | Per role, its tools' summed result tokens and their share of the role's, most first; a role that read no tool result is… | `packages/agent-factory/src/stats/insights-roles.ts:28-39` |
| [`waitingOf`](#interface-waitingOf) | function | ×1 | ×1 | Per role, waiting time over wall time of its rows with both known, and its 3 rows of highest share; a role without such… | `packages/agent-factory/src/stats/insights-roles.ts:64-77` |

<a id="interface-parallelismOf"></a>

**`parallelismOf`** · `packages/agent-factory/src/stats/insights-roles.ts:58-61` · function · ×2 files · ×2 uses

```ts
export function parallelismOf(waves: readonly InsightWave[], at: string): ParallelismInsight
```

Per wave, its rows' known agent time over its wall time (a live wave's runs to `at`), with the box over the known ratios.

<a id="interface-contextOf"></a>

**`contextOf`** · `packages/agent-factory/src/stats/insights-roles.ts:21-25` · function · ×1 files · ×1 uses

```ts
export function contextOf(waves: readonly InsightWave[], facts: RunFacts): Partial<Record<AgentType, RoleContext>>
```

Context cost per role: tokens of its rows with figures, launch composition of its launches in covered scope waves.

<a id="interface-folderWaitsOf"></a>

**`folderWaitsOf`** · `packages/agent-factory/src/stats/insights-roles.ts:80-85` · function · ×1 files · ×1 uses

```ts
export function folderWaitsOf(waves: readonly InsightWave[], facts: RunFacts): FolderWaits
```

Per role, how long its launches waited for their folder and, for a reading role, how full the reading folders were.

<a id="interface-launchComposition"></a>

**`launchComposition`** · `packages/agent-factory/src/stats/insights-roles.ts:132-138` · function · ×1 files · ×1 uses

```ts
export function launchComposition(launches: readonly LaunchFact[]): LaunchComposition
```

What the first contexts of `launches` were made of, summed.

<a id="interface-overheadOf"></a>

**`overheadOf`** · `packages/agent-factory/src/stats/insights-roles.ts:42-55` · function · ×1 files · ×1 uses

```ts
export function overheadOf(waves: readonly InsightWave[]): OrchestrationOverhead
```

Cost and output of the orchestrating roles against every row, and each wave's time to its first task.

<a id="interface-toolInputOf"></a>

**`toolInputOf`** · `packages/agent-factory/src/stats/insights-roles.ts:28-39` · function · ×1 files · ×1 uses

```ts
export function toolInputOf(waves: readonly InsightWave[]): Partial<Record<AgentType, ToolInputShare[]>>
```

Per role, its tools' summed result tokens and their share of the role's, most first; a role that read no tool result is left out.

<a id="interface-waitingOf"></a>

**`waitingOf`** · `packages/agent-factory/src/stats/insights-roles.ts:64-77` · function · ×1 files · ×1 uses

```ts
export function waitingOf(waves: readonly InsightWave[]): Partial<Record<AgentType, RoleWaiting>>
```

Per role, waiting time over wall time of its rows with both known, and its 3 rows of highest share; a role without such a row is left out.
