# `src/frontend/features/pi/InsightBlockers.tsx`

What blocks the factory, for the Analytics tab: failed calls, waiting share per role and the error log (contract…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BlockerViews`](#interface-BlockerViews) | function | ×1 | ×1 | Failed calls by tool and role, and the waiting share per role. | `src/frontend/features/pi/InsightBlockers.tsx:36-48` |
| [`ErrorLogView`](#interface-ErrorLogView) | function | ×1 | ×1 | The error log, collapsed: its summary counts by kind and provider, expanded it lists the events, oldest first. | `src/frontend/features/pi/InsightBlockers.tsx:171-183` |

<a id="interface-BlockerViews"></a>

**`BlockerViews`** · `src/frontend/features/pi/InsightBlockers.tsx:36-48` · function · ×1 files · ×1 uses

```tsx
export function BlockerViews({ failures, waiting, openAgentWindow }: {
  failures: ToolFailures[] | null
  waiting: Partial<Record<AgentType, RoleWaiting>>
  openAgentWindow: OpenAgentWindow | null
}): ReactNode
```

Failed calls by tool and role, and the waiting share per role.

<a id="interface-ErrorLogView"></a>

**`ErrorLogView`** · `src/frontend/features/pi/InsightBlockers.tsx:171-183` · function · ×1 files · ×1 uses

```tsx
export function ErrorLogView({ errors, openAgentWindow }: { errors: ErrorLog | null; openAgentWindow: OpenAgentWindow | null }): ReactNode
```

The error log, collapsed: its summary counts by kind and provider, expanded it lists the events, oldest first.
