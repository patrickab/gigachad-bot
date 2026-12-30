# `src/frontend/features/pi/session-page/Orchestrators.tsx`

The running orchestrators of a session: one row per wave, unfolding to the specification it builds.

An orchestrator is the factory agent that runs a wave of coding tasks. The rows stand at the top of the session's log.

Consumes:
- The session's wave rows, its plan cards and brainstorm

Provides:
- Per running wave: status dot, progress, and buttons that open the orchestrator's page and the plan

Facts:
- Finished waves are left out, and nothing renders without a running one
- The orchestrator button exists only where an agent window host does

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/cardRuns.ts`](../../factory/panel/cardRuns.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/waveTone.ts`](../../factory/panel/waveTone.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Orchestrators`](#interface-Orchestrators) | function | ×1 | ×1 |  | `src/frontend/features/pi/session-page/Orchestrators.tsx:33-82` |

<a id="interface-Orchestrators"></a>

**`Orchestrators`** · `src/frontend/features/pi/session-page/Orchestrators.tsx:33-82` · function · ×1 files · ×1 uses

```tsx
export function Orchestrators({ waves, plans, brainstorm, onOpenRecord }: {
  waves: readonly FactoryWaveRow[]
  plans: readonly OverviewCard[]
  brainstorm: BrainstormData
  onOpenRecord: (target: DocumentTarget, title: string, repo?: string) => void
})
```
