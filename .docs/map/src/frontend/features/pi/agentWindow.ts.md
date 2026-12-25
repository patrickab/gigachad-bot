# `src/frontend/features/pi/agentWindow.ts`

Lets any view open a factory agent's floating window by the agent's handle, through a React context

The windows live in the factory feature, which imports this feature; the context lets views here open one without importing back.

Consumes:
- A provider in the workspace surface that owns the floating windows

Provides:
- A hook that returns the function opening an agent's window, or null when no window host is above

Invariants:
- The context stays in features/pi: features/factory may import features/pi, never the reverse
- Callers handle null by showing no factory interaction

Facts:
- Handles have the form `<role>:<id>`, for example `coder:<taskId>` or `orchestrator:<waveId>`

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/pi/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAgentWindow`](#interface-useAgentWindow) | function | ×8 | ×9 |  | `src/frontend/features/pi/agentWindow.ts:12-14` |
| [`OpenAgentWindow`](#interface-OpenAgentWindow) | type | ×4 | ×13 |  | `src/frontend/features/pi/agentWindow.ts:8` |
| [`AgentWindowContext`](#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/agentWindow.ts:10` |

<a id="interface-useAgentWindow"></a>

**`useAgentWindow`** · `src/frontend/features/pi/agentWindow.ts:12-14` · function · ×8 files · ×9 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

<a id="interface-OpenAgentWindow"></a>

**`OpenAgentWindow`** · `src/frontend/features/pi/agentWindow.ts:8` · type · ×4 files · ×13 uses

```ts
export type OpenAgentWindow
```

<a id="interface-AgentWindowContext"></a>

**`AgentWindowContext`** · `src/frontend/features/pi/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```
