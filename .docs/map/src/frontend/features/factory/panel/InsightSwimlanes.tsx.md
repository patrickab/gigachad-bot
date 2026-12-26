# `src/frontend/features/factory/panel/InsightSwimlanes.tsx`

Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role

Part of the factory's Analytics tab. For a single wave (a batch of tasks agents work on) it shows when each agent started and stopped, so gaps and overlaps are visible, and opens an agent's window on click.

Consumes:
- The lanes of the factory's insights answer, with start and end in milliseconds since the wave began
- An agent window opener, null where no window host exists

Provides:
- The swimlane figure of one wave, or a line saying it had no agents

Invariants:
- An unknown end is drawn as a tick at the start and reads "unknown", never as a finished bar
- Lanes keep the answer's order and roles appear in the order of their first lane

Facts:
- The axis ends at the latest known lane end, or start for a lane without one, not at the wave's own end
- The gate-runs line always reads "not recorded": the lanes hold no gate runs, and the answer's runtime part gives a wave's gates as run counts and summed times, without when they ran
- A lane is a button only when a window opener is present

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsightSwimlanes`](#interface-InsightSwimlanes) | function | ×1 | ×1 | One wave's lanes as bars on an axis of time since the wave began. | `src/frontend/features/factory/panel/InsightSwimlanes.tsx:25-45` |

<a id="interface-InsightSwimlanes"></a>

**`InsightSwimlanes`** · `src/frontend/features/factory/panel/InsightSwimlanes.tsx:25-45` · function · ×1 files · ×1 uses

```tsx
export function InsightSwimlanes({ lanes, openAgentWindow }: { lanes: InsightLane[]; openAgentWindow: OpenAgentWindow | null }): ReactNode
```

One wave's lanes as bars on an axis of time since the wave began.
