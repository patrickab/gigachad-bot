# `packages/agent-factory/scripts/quality-baseline.ts`

Prints the quality figures of the factory's work in a time window, each with the number of cases it rests on: releases,…

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../src/agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../src/agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../src/agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../src/agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../src/answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../src/base/engine.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../src/base/home.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../src/base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../src/base/util.ts.md)
- [`packages/agent-factory/src/stats/insights-hand-overs.ts`](../src/stats/insights-hand-overs.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](../src/stats/insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../src/stats/insights.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../src/wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../src/wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Figure`](#interface-Figure) | type | ×0 | ×0 | Null without a case. | `packages/agent-factory/scripts/quality-baseline.ts:34` |
| [`FirstReviews`](#interface-FirstReviews) | type | ×0 | ×0 |  | `packages/agent-factory/scripts/quality-baseline.ts:35` |
| [`LeftOutLaunches`](#interface-LeftOutLaunches) | type | ×0 | ×0 | `earlierProcesses`: launches of releases whose agents were Pi processes, no engine threads: on neither path. | `packages/agent-factory/scripts/quality-baseline.ts:37` |
| [`QualityBaseline`](#interface-QualityBaseline) | type | ×0 | ×0 |  | `packages/agent-factory/scripts/quality-baseline.ts:47-65` |
| [`RoleHandOvers`](#interface-RoleHandOvers) | type | ×0 | ×0 |  | `packages/agent-factory/scripts/quality-baseline.ts:38-45` |
| [`baselineText`](#interface-baselineText) | function | ×0 | ×0 |  | `packages/agent-factory/scripts/quality-baseline.ts:347-380` |
| [`qualityBaseline`](#interface-qualityBaseline) | function | ×0 | ×0 | The figures of `window`; `engine` holds the agents' transcripts. | `packages/agent-factory/scripts/quality-baseline.ts:68-79` |

<a id="interface-Figure"></a>

**`Figure`** · `packages/agent-factory/scripts/quality-baseline.ts:34` · type · ×0 files · ×0 uses

```ts
export type Figure
```

Null without a case.

<a id="interface-FirstReviews"></a>

**`FirstReviews`** · `packages/agent-factory/scripts/quality-baseline.ts:35` · type · ×0 files · ×0 uses

```ts
export type FirstReviews
```

<a id="interface-LeftOutLaunches"></a>

**`LeftOutLaunches`** · `packages/agent-factory/scripts/quality-baseline.ts:37` · type · ×0 files · ×0 uses

```ts
export type LeftOutLaunches
```

`earlierProcesses`: launches of releases whose agents were Pi processes, no engine threads: on neither path.

<a id="interface-QualityBaseline"></a>

**`QualityBaseline`** · `packages/agent-factory/scripts/quality-baseline.ts:47-65` · type · ×0 files · ×0 uses

```ts
export type QualityBaseline
```

<a id="interface-RoleHandOvers"></a>

**`RoleHandOvers`** · `packages/agent-factory/scripts/quality-baseline.ts:38-45` · type · ×0 files · ×0 uses

```ts
export type RoleHandOvers
```

<a id="interface-baselineText"></a>

**`baselineText`** · `packages/agent-factory/scripts/quality-baseline.ts:347-380` · function · ×0 files · ×0 uses

```ts
export function baselineText(baseline: QualityBaseline): string
```

<a id="interface-qualityBaseline"></a>

**`qualityBaseline`** · `packages/agent-factory/scripts/quality-baseline.ts:68-79` · function · ×0 files · ×0 uses

```ts
export async function qualityBaseline(window: TimeWindow, engine: Engine): Promise<QualityBaseline>
```

The figures of `window`; `engine` holds the agents' transcripts.
