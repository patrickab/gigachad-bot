# `src/frontend/features/factory/panel/agentWindow.ts`

Opens an agent's floating window by its factory handle (`coder:<taskId>`, `orchestrator:<waveId>`, ...).

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../pi/useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAgentWindow`](#interface-useAgentWindow) | function | ×8 | ×9 |  | `src/frontend/features/factory/panel/agentWindow.ts:12-14` |
| [`OpenAgentWindow`](#interface-OpenAgentWindow) | type | ×4 | ×13 |  | `src/frontend/features/factory/panel/agentWindow.ts:8` |
| [`AgentWindowContext`](#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/agentWindow.ts:10` |

<a id="interface-useAgentWindow"></a>

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:12-14` · function · ×8 files · ×9 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

<a id="interface-OpenAgentWindow"></a>

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:8` · type · ×4 files · ×13 uses

```ts
export type OpenAgentWindow
```

<a id="interface-AgentWindowContext"></a>

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```
