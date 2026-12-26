# `src/frontend/features/factory-panel/InsightSwimlanes.tsx`

Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went".

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/features/factory-panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/factory-panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsightSwimlanes`](#interface-InsightSwimlanes) | function | ×1 | ×1 | One wave's lanes as bars on an axis of time since the wave began. | `src/frontend/features/factory-panel/InsightSwimlanes.tsx:25-45` |

<a id="interface-InsightSwimlanes"></a>

**`InsightSwimlanes`** · `src/frontend/features/factory-panel/InsightSwimlanes.tsx:25-45` · function · ×1 files · ×1 uses

```tsx
export function InsightSwimlanes({ lanes, openAgentWindow }: { lanes: InsightLane[]; openAgentWindow: OpenAgentWindow | null }): ReactNode
```

One wave's lanes as bars on an axis of time since the wave began.
