# `src/frontend/features/pi/factory/FactoryOverview.tsx`

The sidebar's factory overview: the plans of a project, or of the agent session in front.

It gives the factory panel's tree of plans its context: opened for a project, that project's plans; following the session in front, a session's own plans, and none for a session without plans or waves. From here the user also opens an entry's or the analytics page, or starts planning in the current chat.

Consumes:
- The thread in front, or for a project without one the project's chat not started yet
- The thread's factory work, which tells whether the session runs plans or waves and under which ids
- The factory panel's sidebar, which draws the tree
- The `brainstorm.open` action, called with the thread's origin

Provides:
- The tree for a started thread or a project's unstarted chat, or a note when there is no thread or the followed session has no plans
- Opening a picked entry and the analytics as pages beside the tab

Facts:
- Only "Plan in this chat" makes a thread a planning session here; looking at the overview does not
- The button is offered only once every id of the thread was read, since opening earlier would point an existing brainstorm at the thread's folder
- Following a session, a spinner shows until it is known whether the session has factory work; opened for a project, the tree shows at once
- The `open_plans` record starts in a layout effect because cached plans end it in an effect of the same commit

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/Spinner.tsx`](../../../components/ui/Spinner.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/factory/openItem.ts`](openItem.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryPage.tsx`](snapFactoryPage.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../projectThread.ts.md)
- [`src/frontend/features/threads/useThreadWork.ts`](../../threads/useThreadWork.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryOverview`](#interface-FactoryOverview) | function | ×0 | ×0 | `projectRepo`: checkout of the project it was opened for, null to follow the session in front. | `src/frontend/features/pi/factory/FactoryOverview.tsx:58-71` |

<a id="interface-FactoryOverview"></a>

**`FactoryOverview`** · `src/frontend/features/pi/factory/FactoryOverview.tsx:58-71` · function · ×0 files · ×0 uses

```tsx
export function FactoryOverview({ projectRepo, isShown }: { projectRepo: string | null; isShown: boolean })
```

`projectRepo`: checkout of the project it was opened for, null to follow the session in front.
