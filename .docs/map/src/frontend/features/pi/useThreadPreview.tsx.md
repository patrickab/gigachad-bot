# `src/frontend/features/pi/useThreadPreview.tsx`

Shows the running preview of a thread's code changes in a panel tab or as a whole-window app.

A thread can work in its own workspace, a separate checkout, of which the backend can run a preview. The backend stops previews that were not selected recently, so this hook selects the thread's preview when its tab comes to the front and keeps doing so while the user looks at it.

Consumes:
- The thread's shared workspace state; no polling of its own
- The backend's preview selection, which runs the two most recently selected per repository and stops one not selected for 15 minutes, unless an agent's browser has a page of it open

Provides:
- The Preview panel for the thread view, empty without an open workspace or a preview

Invariants:
- The repeat interval (5 minutes) stays well below the backend's idle limit
- A background tab never selects a preview: it would push out the one in use; a hidden page skips the repeated selection, but not the one when the tab comes to the front or its workspace opens
- The repeated selection skips a failed preview, since a selection restarts it; the tab coming to the front selects it all the same

State:
- Every selection's answer is written into the shared workspace state, so all its readers see it

Facts:
- The whole-window view closes from sight when the tab goes to the background and returns with it

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/PreviewAppView.tsx`](PreviewAppView.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadPreview`](#interface-useThreadPreview) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadPreview.tsx:96-99` |
| [`KEEP_ALIVE_MS`](#interface-KEEP_ALIVE_MS) | constant | ×0 | ×0 | Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle. | `src/frontend/features/pi/useThreadPreview.tsx:20` |
| [`ThreadPreview`](#interface-ThreadPreview) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadPreview.tsx:22-25` |

<a id="interface-useThreadPreview"></a>

**`useThreadPreview`** · `src/frontend/features/pi/useThreadPreview.tsx:96-99` · function · ×1 files · ×1 uses

```tsx
export function useThreadPreview(threadId: string): ThreadPreview
```

<a id="interface-KEEP_ALIVE_MS"></a>

**`KEEP_ALIVE_MS`** · `src/frontend/features/pi/useThreadPreview.tsx:20` · constant · ×0 files · ×0 uses

```tsx
export const KEEP_ALIVE_MS
```

Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle.

<a id="interface-ThreadPreview"></a>

**`ThreadPreview`** · `src/frontend/features/pi/useThreadPreview.tsx:22-25` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadPreview
```
