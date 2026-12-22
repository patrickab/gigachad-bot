# `packages/agent-factory/src/stats/insights-runtime.ts`

The `runtime` section of the `insights` answer (contract insights-sections): each covered wave's wall time split into…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runtimeOf`](#interface-runtimeOf) | function | ×1 | ×1 | The `RuntimeInsight` of `waves`; a live wave's wall time runs to `at`. | `packages/agent-factory/src/stats/insights-runtime.ts:22-36` |

<a id="interface-runtimeOf"></a>

**`runtimeOf`** · `packages/agent-factory/src/stats/insights-runtime.ts:22-36` · function · ×1 files · ×1 uses

```ts
export function runtimeOf(waves: readonly InsightWave[], facts: RunFacts, at: string, scope: "all" | "wave"): RuntimeInsight
```

The `RuntimeInsight` of `waves`; a live wave's wall time runs to `at`.
