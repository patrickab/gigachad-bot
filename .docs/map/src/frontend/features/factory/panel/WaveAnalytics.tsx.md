# `src/frontend/features/factory/panel/WaveAnalytics.tsx`

The factory's analytics page: where money and time went, for all waves or a single one

A wave is one batch of tasks the agent factory builds, reviews and merges together. The page loads the factory's computed insights for the chosen scope and lays them out as a summary and details; with one wave selected, its per-agent table can be opened below.

Consumes:
- The factory's `insights` answer, checked by the shared factory answer parser; a rejected shape is shown as an error
- The factory's `waves.table` answer for the per-agent table, loaded only when it is opened
- The agent window host, to open an outlier's or a row's agent; inert without a host

Provides:
- The analytics view for a list of waves given by its caller, to which a wave opened from the summary is added

Invariants:
- A null figure does not read 0: it is "unknown" in the headline, role table, bar and box charts and swimlanes, and "not recorded" in the stacked charts and the context, runtime, blocker, specification and standstill views
- The context, runtime, blocker, specification and standstill views draw no section headings of their own: this file wraps them in titled sections

State:
- The selected scope, the wave opened from the summary and the table's sort order are component state

Facts:
- The load functions passed to `useLoaded` are module level on purpose: they have to keep their identity
- `waves.table` is not run through the answer parser, unlike `insights`
- The factory summarizes only all waves together: for a single wave the details show directly instead of behind a fold
- Reasoning tokens are part of the output tokens, so they are left out of the token stack
- The per-task bars show the median, because the answer gives no mean
- Specifications and the chart of wall time by role appear only for all waves; swimlanes only for one wave

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/factory/panel/InsightContext.tsx`](InsightContext.tsx.md)
- [`src/frontend/features/factory/panel/InsightHandOvers.tsx`](InsightHandOvers.tsx.md)
- [`src/frontend/features/factory/panel/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/factory/panel/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/factory/panel/InsightStandstills.tsx`](InsightStandstills.tsx.md)
- [`src/frontend/features/factory/panel/InsightSummary.tsx`](InsightSummary.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/sortableTable.tsx`](sortableTable.tsx.md)
- [`src/frontend/features/factory/panel/waveAnalytics.ts`](waveAnalytics.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryAnalyticsPage.tsx`](../../pi/factory/FactoryAnalyticsPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveAnalytics`](#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:58-88` |

<a id="interface-WaveAnalytics"></a>

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:58-88` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```
