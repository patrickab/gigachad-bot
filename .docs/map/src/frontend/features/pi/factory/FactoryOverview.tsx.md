# `src/frontend/features/pi/factory/FactoryOverview.tsx`

The sidebar's factory overview for the thread in front: its repository's plans and links to factory pages.

It links to the graph of all plans, the analytics and the agent docs, and lets the user start planning in the current chat.

Consumes:
- The front thread, its factory work and the shared factory sidebar
- The `brainstorm.open` action, called with the thread's origin

Provides:
- The overview for a started thread, for a chat not started yet, or a note when no thread is in front

Facts:
- Only "Plan in this chat" makes a thread a planning session here; looking at the overview does not
- It is offered only once every id of the thread was read, since opening earlier would point an existing brainstorm at the thread's folder
- The `open_plans` record starts in a layout effect because cached plans end it in an effect of the same commit

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../projectThread.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../useThreadWork.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryOverview`](#interface-FactoryOverview) | function | ×0 | ×0 | `isSlim`: it lies in the sidebar, where the trees show no figures. | `src/frontend/features/pi/factory/FactoryOverview.tsx:80-97` |

<a id="interface-FactoryOverview"></a>

**`FactoryOverview`** · `src/frontend/features/pi/factory/FactoryOverview.tsx:80-97` · function · ×0 files · ×0 uses

```tsx
export function FactoryOverview({ isSlim = false, ...props }: OverviewProps & { isSlim?: boolean })
```

`isSlim`: it lies in the sidebar, where the trees show no figures.
