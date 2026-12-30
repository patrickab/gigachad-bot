# `src/frontend/features/factory/panel/agentWindow.ts`

The context through which any view below the app shell opens a factory agent's page

Consumes:
- An opener provided by the app shell; without one there is nowhere to open an agent

Provides:
- The hook that returns the opener, or null, and the snap view kind of an agent's page

Facts:
- It lies in `panel/` because both the Pi tab and the factory's views open agents, and the lint boundary lets `features/pi` import only `factory/panel`, not the rest of `features/factory`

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
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../pi/session-page/Orchestrators.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAgentWindow`](#interface-useAgentWindow) | function | ×9 | ×10 | Null where there is no place to open an agent's page, as on the phone. | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`OpenAgentWindow`](#interface-OpenAgentWindow) | type | ×4 | ×13 | Takes the factory's handle of the agent: `coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ... | `src/frontend/features/factory/panel/agentWindow.ts:10` |
| [`AGENT_VIEW`](#interface-AGENT_VIEW) | constant | ×2 | ×3 | The kind under which an agent's page is known to the snap views. | `src/frontend/features/factory/panel/agentWindow.ts:7` |
| [`AgentWindowContext`](#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |

<a id="interface-useAgentWindow"></a>

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×9 files · ×10 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

Null where there is no place to open an agent's page, as on the phone.

<a id="interface-OpenAgentWindow"></a>

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · type · ×4 files · ×13 uses

```ts
export type OpenAgentWindow
```

Takes the factory's handle of the agent: `coder:<taskId>`, `orchestrator:<waveId>`, ...

<a id="interface-AGENT_VIEW"></a>

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:7` · constant · ×2 files · ×3 uses

```ts
export const AGENT_VIEW
```

The kind under which an agent's page is known to the snap views.

<a id="interface-AgentWindowContext"></a>

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:12` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```
