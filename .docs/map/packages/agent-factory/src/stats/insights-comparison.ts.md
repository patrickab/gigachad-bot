# `packages/agent-factory/src/stats/insights-comparison.ts`

Computes what each wave took and cost, and compares merged waves before and after a time or a factory release.

These are the `measures` and `comparison` sections of the insights answer: time from start to merge, waits, and the cost of wake-ups and reviews, also grouped by the coder models used.

Consumes:
- Waves as the insights sections read them and the run facts; it is pure

Provides:
- Per-wave measures in the order of the waves given
- Five-number summaries of merged waves on both sides of a split, over all waves and per set of coder models; a split that is neither an ISO time nor one launching release's prefix is refused as `invalid`

Invariants:
- A comparison needs the run facts of all waves: releases are ordered by their first recorded launch in them

Facts:
- A wave that ran on both sides of the split, or whose start or release is unknown, is listed as left out; a wave merged before a time split counts as before even with an unknown start
- `workMs` is the start-to-merge time without the merge hold
- A wave starts at its orchestrator's first launch, else any agent's, else its first run
- An open wait runs to the wave's end, else to the answer's time
- A wave without wake-up facts has unknown wake-ups, and a review without a scope counts as `unknown`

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
