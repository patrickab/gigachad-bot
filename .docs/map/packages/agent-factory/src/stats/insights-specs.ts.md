# `packages/agent-factory/src/stats/insights-specs.ts`

Compares what each specification asked for with what building it took: waves, tasks, rounds, cost and duration.

A specification is one part of a plan that waves of tasks implement. Setting its recorded size and estimate beside the real effort shows how well estimates hold.

Consumes:
- The recorded inputs of a plan's specifications from the run facts
- The waves in scope with their tables, runs and tasks

Provides:
- One outcome per plan and specification served by the waves, in order of first appearance
- The rule for a task's rounds, which insights.ts uses as well

Invariants:
- A specification is identified by plan and id together, since ids repeat across plans
- Only tasks that left `pending` count

Facts:
- A wave that serves two specifications counts fully in both, so costs must not be summed over specifications
- Duration runs from the first wave's start to the last wave's end and is null while one still runs
- A task has 0 rounds without a coder or documenter row, else 1 plus the later rounds

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`roundsOf`](#interface-roundsOf) | function | ×2 | ×2 | The task's rounds from its coder or documenter row; 0 without one. | `packages/agent-factory/src/stats/insights-specs.ts:45-49` |
| [`specificationsOf`](#interface-specificationsOf) | function | ×1 | ×1 | One outcome per (plan, specification) served by `waves`, in the order of first appearance. | `packages/agent-factory/src/stats/insights-specs.ts:16-27` |

<a id="interface-roundsOf"></a>

**`roundsOf`** · `packages/agent-factory/src/stats/insights-specs.ts:45-49` · function · ×2 files · ×2 uses

```ts
export function roundsOf(wave: InsightWave, taskId: string): number
```

The task's rounds from its coder or documenter row; 0 without one.

<a id="interface-specificationsOf"></a>

**`specificationsOf`** · `packages/agent-factory/src/stats/insights-specs.ts:16-27` · function · ×1 files · ×1 uses

```ts
export function specificationsOf(waves: readonly InsightWave[], facts: RunFacts): SpecificationOutcome[]
```

One outcome per (plan, specification) served by `waves`, in the order of first appearance.
