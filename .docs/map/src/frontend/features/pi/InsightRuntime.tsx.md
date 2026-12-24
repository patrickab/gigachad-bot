# `src/frontend/features/pi/InsightRuntime.tsx`

Analytics views of where the factory's running time went and how many agents worked in parallel

Part of the factory's Analytics tab. It splits the wall time of a wave (a batch of tasks agents work on), or of all waves whose run facts were recorded, into parts such as agents running, gates (automatic checks) and waiting, and shows the effective parallelism beside it.

Consumes:
- The runtime total and parallelism parts of the factory's insights answer
- The factory's list of runtime parts, which sets the order of the bar's segments

Provides:
- The wall-time bar, the gate time by kind and step, and the parallelism figures

Invariants:
- No figure is computed here
- A null runtime reads "not recorded"

State:
- Whether the gate breakdown is open

Facts:
- For one wave the figures come from the first entry of the parallelism waves; over all waves the headline is the median
- Coders running, average and peak, are always "not recorded" over all waves
- The gate breakdown button appears only when gates or gate steps exist
- An unknown runtime part or gate kind shows its raw name

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RuntimeViews`](#interface-RuntimeViews) | function | ×1 | ×1 | Runtime breakdown with its gates, then effective parallelism. | `src/frontend/features/pi/InsightRuntime.tsx:40-53` |

<a id="interface-RuntimeViews"></a>

**`RuntimeViews`** · `src/frontend/features/pi/InsightRuntime.tsx:40-53` · function · ×1 files · ×1 uses

```tsx
export function RuntimeViews({ runtime, parallelism, isAllWaves }: {
  runtime: RuntimeBreakdown | null
  parallelism: ParallelismInsight
  isAllWaves: boolean
}): ReactNode
```

Runtime breakdown with its gates, then effective parallelism.
