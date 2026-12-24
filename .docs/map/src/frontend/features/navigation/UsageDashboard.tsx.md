# `src/frontend/features/navigation/UsageDashboard.tsx`

Dashboard of token use and cost over time, by provider, model, day and project.

Opened in a floating window from the sidebar's usage section. It covers the session files of every agent harness and shows costs as if billed at full API rates.

Consumes:
- The backend's usage report for a time range and granularity: summary, time series, provider shares and breakdowns, all computed there

Provides:
- A forced refresh that asks the backend for a new report instead of a plain load

Invariants:
- A new request aborts the previous one, and an aborted request must not touch the state

State:
- Selected range, granularity, metric and breakdown are local and reset when the window closes

Facts:
- Ported from ompweb (MIT, Copyright (c) 2026 agegr), hence its inline styles and own theme variables, which one table maps onto the app's
- A failed refresh keeps the last report on screen with the error above it; only a first load that fails shows the error page
- Provider bar segments are at least 2% wide, so small shares are drawn larger than they are

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/usageReport.ts`](../../lib/domain/usageReport.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageDashboard`](#interface-UsageDashboard) | function | ×1 | ×1 | Token and cost dashboard over every harness's session files (ported from ompweb, MIT, Copyright (c) 2026 agegr). | `src/frontend/features/navigation/UsageDashboard.tsx:67-73` |

<a id="interface-UsageDashboard"></a>

**`UsageDashboard`** · `src/frontend/features/navigation/UsageDashboard.tsx:67-73` · function · ×1 files · ×1 uses

```tsx
export function UsageDashboard()
```

Token and cost dashboard over every harness's session files (ported from ompweb, MIT, Copyright (c) 2026 agegr).
