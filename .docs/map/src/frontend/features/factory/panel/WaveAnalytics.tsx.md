# `src/frontend/features/factory/panel/WaveAnalytics.tsx`

Analytics tab of the Factory sidebar: where the factory's money and time went, for all waves or a single one

A wave is one batch of tasks the agent factory builds, reviews and merges together. The tab loads the factory's computed insights for the chosen scope and lays them out as charts and tables: cost, time, standstills, per-task figures, blockers, specifications, outliers and the trend over plans. With one wave selected, its per-agent table can be opened below.

Consumes:
- The factory's `insights` answer, checked by the shared factory answer parser; a rejected shape is shown as a problem line
- The factory's `waves.table` answer for the per-agent drill-down, loaded only when it is opened
- The agent window host, to open an outlier's or a row's agent; inert without a host

Provides:
- The analytics view for a list of waves given by its caller

Invariants:
- Every figure comes from the answer; this file only formats it and maps it to chart rows
- A null figure never reads 0: it is "unknown" in the headline, role table and charts, "not recorded" in the context, runtime and blocker views, and `?` in the per-agent table
- A result loaded for an earlier scope never shows after the scope changed

State:
- The selected scope, the last read and the table's sort order are component state; nothing is cached between scopes

Facts:
- The load function passed to the read hook must be stable (module level): it is an effect dependency
- `waves.table` is not run through the answer parser, unlike `insights`
- The answer is typed as the parser's `insights` type, not the published one: an older factory release sends no standstills
- Reasoning tokens are part of the output tokens, so they are left out of the token stack
- The per-task bars show the median, because the answer gives no mean
- Specifications, trend and the chart of wall time by role appear only for all waves; swimlanes only for one wave

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/factory/panel/InsightContext.tsx`](InsightContext.tsx.md)
- [`src/frontend/features/factory/panel/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/factory/panel/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/factory/panel/InsightStandstills.tsx`](InsightStandstills.tsx.md)
- [`src/frontend/features/factory/panel/InsightSummary.tsx`](InsightSummary.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/waveAnalytics.ts`](waveAnalytics.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/ThreadAnalytics.tsx`](../../pi/factory/ThreadAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveAnalytics`](#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:89-119` |

<a id="interface-WaveAnalytics"></a>

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:89-119` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```
