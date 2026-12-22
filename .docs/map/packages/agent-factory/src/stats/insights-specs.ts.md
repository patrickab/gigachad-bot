# `packages/agent-factory/src/stats/insights-specs.ts`

The `specifications` section of the `insights` answer (contract insights-sections): per specification served by the…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`roundsOf`](#interface-roundsOf) | function | ×1 | ×1 | The task's rounds from its coder or documenter row; 0 without one. | `packages/agent-factory/src/stats/insights-specs.ts:45-49` |
| [`specificationsOf`](#interface-specificationsOf) | function | ×1 | ×1 | One outcome per (plan, specification) served by `waves`, in the order of first appearance. | `packages/agent-factory/src/stats/insights-specs.ts:16-27` |

<a id="interface-roundsOf"></a>

**`roundsOf`** · `packages/agent-factory/src/stats/insights-specs.ts:45-49` · function · ×1 files · ×1 uses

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
