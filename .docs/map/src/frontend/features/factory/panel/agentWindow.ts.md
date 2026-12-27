# `src/frontend/features/factory/panel/agentWindow.ts`

Opens an agent's page by its factory handle (`coder:<taskId>`, `orchestrator:<waveId>`, ...).

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../snapAgentView.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../pi/factory/FactoryOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAgentWindow`](#interface-useAgentWindow) | function | ×8 | ×9 |  | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`OpenAgentWindow`](#interface-OpenAgentWindow) | type | ×4 | ×13 |  | `src/frontend/features/factory/panel/agentWindow.ts:11` |
| [`AGENT_VIEW`](#interface-AGENT_VIEW) | constant | ×2 | ×3 | Names the kind of an agent's page, for who asks which agent is on screen. | `src/frontend/features/factory/panel/agentWindow.ts:9` |
| [`AgentWindowContext`](#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:13` |

<a id="interface-useAgentWindow"></a>

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×8 files · ×9 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

<a id="interface-OpenAgentWindow"></a>

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:11` · type · ×4 files · ×13 uses

```ts
export type OpenAgentWindow
```

<a id="interface-AGENT_VIEW"></a>

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:9` · constant · ×2 files · ×3 uses

```ts
export const AGENT_VIEW
```

Names the kind of an agent's page, for who asks which agent is on screen.

<a id="interface-AgentWindowContext"></a>

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:13` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```
