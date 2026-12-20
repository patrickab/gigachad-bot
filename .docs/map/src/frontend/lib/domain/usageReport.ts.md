# `src/frontend/lib/domain/usageReport.ts`

Usage dashboard report, the shape `GET /api/threads/usage/report` returns (`src/lib/usage_report.py`). Adapted from…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageGranularity`](#interface-UsageGranularity) | type | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageReport`](#interface-UsageReport) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:9-52` |
| [`UsageTimeRange`](#interface-UsageTimeRange) | type | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`UsageBreakdownView`](#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageMetricView`](#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |

<a id="interface-UsageGranularity"></a>

**`UsageGranularity`** · `src/frontend/lib/domain/usageReport.ts:5` · type · ×2 files · ×3 uses

```ts
export type UsageGranularity
```

<a id="interface-UsageReport"></a>

**`UsageReport`** · `src/frontend/lib/domain/usageReport.ts:9-52` · interface · ×2 files · ×3 uses

```ts
export interface UsageReport
```

<a id="interface-UsageTimeRange"></a>

**`UsageTimeRange`** · `src/frontend/lib/domain/usageReport.ts:4` · type · ×2 files · ×3 uses

```ts
export type UsageTimeRange
```

<a id="interface-UsageBreakdownView"></a>

**`UsageBreakdownView`** · `src/frontend/lib/domain/usageReport.ts:7` · type · ×1 files · ×1 uses

```ts
export type UsageBreakdownView
```

<a id="interface-UsageMetricView"></a>

**`UsageMetricView`** · `src/frontend/lib/domain/usageReport.ts:6` · type · ×1 files · ×1 uses

```ts
export type UsageMetricView
```
