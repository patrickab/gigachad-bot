# `src/frontend/features/pi/useThreadFactory.tsx`

Connects an agent thread to the agent factory: its Factory panel, the top bar's button, active agents and cost.

The factory files its work under the id of the session that started it, and one thread can have up to three such ids over its life. This hook reads the factory's data for each, merges it into one panel, and starts a brainstorm (the factory's planning record) when the owner first opens the panel.

Consumes:
- The factory work per session id, one read for each distinct id
- The factory call `brainstorm.open`
- The thread's summary: harness session id and, for an imported Pi session, its file name `<timestamp>_<session id>.jsonl`

Provides:
- The Factory panel for the thread view, null while the thread has no factory work and opening did not fail
- The active agents, total known cost and Factory button of the top bar

Invariants:
- New factory work belongs to the harness's session id, or to the thread id until the harness has started
- A brainstorm is opened only when every id has an answer and no failed read, where an answer the browser stored counts until the first read ends: opening after a failed read would re-point an existing brainstorm at this thread's folder
- Panel and button show only where a host for agent windows is provided above the view

Facts:
- The factory is read while the thread's tab is in front and the page visible, also for a thread that never had factory work and without a window host; a background tab keeps its last answers
- Cost is null, not zero, while no read knows it
- Of several brainstorms the harness session's own wins, then the thread's, then the imported one
- Each click on the button reveals the panel again, also when the panel first appears because of that click
- The panel's code loads when it is first shown; the reveal request reaches it on mount, so a click during loading is not lost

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
