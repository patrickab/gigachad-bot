# `src/frontend/features/pi/useThreadPreview.tsx`

A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel and "open as app".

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
