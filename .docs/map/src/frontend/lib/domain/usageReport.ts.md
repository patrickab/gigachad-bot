# `src/frontend/lib/domain/usageReport.ts`

Types of the usage dashboard's report: cost and tokens by provider, model, day and project

The backend scans agent transcripts and answers one report for a chosen time range; the usage dashboard draws it. The shape is adapted from the MIT-licensed ompweb project.

Consumes:
- The answer of `GET /api/threads/usage/report`, built in `src/lib/model_access/usage_report.py`

Provides:
- The report's shape and the choices of time range, granularity, metric and breakdown

Invariants:
- The shape is hand-written, not taken from the generated schema: a change in the backend's report must be repeated here

Facts:
- Part of the cost is an estimate: `costQuality` gives the percentages reported by the provider, priced from model rates and left unpriced

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageGranularity`](#interface-UsageGranularity) | type | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageReport`](#interface-UsageReport) | interface | ×2 | ×7 |  | `src/frontend/lib/domain/usageReport.ts:9-54` |
| [`UsageTimeRange`](#interface-UsageTimeRange) | type | ×2 | ×4 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`UsageBreakdownView`](#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageMetricView`](#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |

<a id="interface-UsageGranularity"></a>

**`UsageGranularity`** · `src/frontend/lib/domain/usageReport.ts:5` · type · ×2 files · ×3 uses

```ts
export type UsageGranularity
```

<a id="interface-UsageReport"></a>

**`UsageReport`** · `src/frontend/lib/domain/usageReport.ts:9-54` · interface · ×2 files · ×7 uses

```ts
export interface UsageReport
```

<a id="interface-UsageTimeRange"></a>

**`UsageTimeRange`** · `src/frontend/lib/domain/usageReport.ts:4` · type · ×2 files · ×4 uses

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
