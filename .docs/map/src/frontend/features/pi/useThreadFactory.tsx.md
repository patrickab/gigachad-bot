# `src/frontend/features/pi/useThreadFactory.tsx`

Connects an agent thread to the agent factory: its Factory panel, the top bar's button, active agents and cost.

The factory files its work under the id of the session that started it, and one thread can have several such ids over its life. This hook merges the factory's data for them into one panel, and starts a brainstorm (the factory's planning record) when the owner first opens the panel.

Consumes:
- The thread's factory work (`useThreadWork`)
- The factory call `brainstorm.open`

Provides:
- The Factory panel for the thread view, null while the thread has no factory work and opening did not fail
- The active agents, total known cost and Factory button of the top bar
- Text of a plan or idea in the panel is asked about and commented on with this thread

Invariants:
- A brainstorm is opened only when every id has an answer and no failed read: opening after a failed read would re-point an existing brainstorm at this thread's folder

Facts:
- Panel and button show only where a host for agent windows is provided above the view
- Each click on the button reveals the panel again
- The panel's code loads when it is first shown; the reveal request reaches it on mount

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/factory/panel/factoryTab.ts`](../factory/panel/factoryTab.ts.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](ThreadAsk.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](useThreadWork.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadFactory`](#interface-ThreadFactory) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadFactory.tsx:35-42` |
| [`useThreadFactory`](#interface-useThreadFactory) | function | ×1 | ×1 | The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`. | `src/frontend/features/pi/useThreadFactory.tsx:45-85` |

<a id="interface-ThreadFactory"></a>

**`ThreadFactory`** · `src/frontend/features/pi/useThreadFactory.tsx:35-42` · interface · ×1 files · ×1 uses

```tsx
export interface ThreadFactory
```

<a id="interface-useThreadFactory"></a>

**`useThreadFactory`** · `src/frontend/features/pi/useThreadFactory.tsx:45-85` · function · ×1 files · ×1 uses

```tsx
export function useThreadFactory(threadId: string, repo: string): ThreadFactory
```

The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`.
