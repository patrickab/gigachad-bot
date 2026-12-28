# `packages/agent-factory/src/stats/insights-comparison.ts`

The `measures` and `comparison` sections of the `insights` answer (contract insights-comparison): per wave its time…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`measuresOf`](#interface-measuresOf) | function | ×2 | ×2 | One per wave, in the order of `waves`; an open wait runs to the wave's end, else to `at`. | `packages/agent-factory/src/stats/insights-comparison.ts:25-29` |
| [`comparisonOf`](#interface-comparisonOf) | function | ×1 | ×1 | The merged waves of `measures` before and after `asked`, a time or a release's commit or unique prefix; `invalid` when… | `packages/agent-factory/src/stats/insights-comparison.ts:35-48` |

<a id="interface-measuresOf"></a>

**`measuresOf`** · `packages/agent-factory/src/stats/insights-comparison.ts:25-29` · function · ×2 files · ×2 uses

```ts
export function measuresOf(waves: readonly InsightWave[], facts: RunFacts, at: string): WaveMeasures[]
```

One per wave, in the order of `waves`; an open wait runs to the wave's end, else to `at`.

<a id="interface-comparisonOf"></a>

**`comparisonOf`** · `packages/agent-factory/src/stats/insights-comparison.ts:35-48` · function · ×1 files · ×1 uses

```ts
export function comparisonOf(measures: readonly WaveMeasures[], facts: RunFacts, asked: string): WaveComparison
```

The merged waves of `measures` before and after `asked`, a time or a release's commit or unique prefix; `invalid` when
it is neither.
