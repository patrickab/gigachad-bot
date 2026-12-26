# `src/frontend/features/factory/panel/InsightBlockers.tsx`

Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log

Part of the factory's Analytics tab, which reports on waves (batches of tasks agents work on). It lets a person see which tools fail, which roles sit waiting and which provider errors occurred, and jump to the agent concerned.

Consumes:
- The failures, waiting and errors parts of the factory's insights answer
- An agent window opener, null where no window host exists

Provides:
- The failed-calls table with the waiting shares, and separately the collapsible error log
- Both without a section heading: the surrounding analytics view supplies it

Invariants:
- Figures come from the answer; the views only format them and scale bars
- Null failures or errors read "not recorded", while an empty failures list draws nothing

State:
- Whether the failed-calls table shows all tools or only the first five

Facts:
- A waiting share can exceed 1 because overlapping waits, such as parallel scout calls, are each counted in full; the bar is capped at full width while the figure shows the real share
- An unknown error kind shows its raw name
- The error count is the number of listed rows, which relies on the answer holding every event in scope
- Agent names are plain text instead of buttons when there is no window opener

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
| [`BlockerViews`](#interface-BlockerViews) | function | ×1 | ×1 | Failed calls by tool and role, and the waiting share per role. | `src/frontend/features/factory/panel/InsightBlockers.tsx:36-48` |
| [`ErrorLogView`](#interface-ErrorLogView) | function | ×1 | ×1 | The error log, collapsed: its summary counts by kind and provider, expanded it lists the events, oldest first. | `src/frontend/features/factory/panel/InsightBlockers.tsx:171-183` |

<a id="interface-BlockerViews"></a>

**`BlockerViews`** · `src/frontend/features/factory/panel/InsightBlockers.tsx:36-48` · function · ×1 files · ×1 uses

```tsx
export function BlockerViews({ failures, waiting, openAgentWindow }: {
  failures: ToolFailures[] | null
  waiting: Partial<Record<AgentType, RoleWaiting>>
  openAgentWindow: OpenAgentWindow | null
}): ReactNode
```

Failed calls by tool and role, and the waiting share per role.

<a id="interface-ErrorLogView"></a>

**`ErrorLogView`** · `src/frontend/features/factory/panel/InsightBlockers.tsx:171-183` · function · ×1 files · ×1 uses

```tsx
export function ErrorLogView({ errors, openAgentWindow }: { errors: ErrorLog | null; openAgentWindow: OpenAgentWindow | null }): ReactNode
```

The error log, collapsed: its summary counts by kind and provider, expanded it lists the events, oldest first.
