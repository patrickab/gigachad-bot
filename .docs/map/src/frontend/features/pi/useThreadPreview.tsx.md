# `src/frontend/features/pi/useThreadPreview.tsx`

Shows the running preview of a thread's code changes in a panel tab or as a whole-window app.

A thread can work in its own workspace, a separate checkout, of which the backend can run a preview. This puts its button and panel into the tab's file panel; starting and keeping it alive is done by the preview hooks it uses.

Consumes:
- The preview read and the start and stop controls of `useWorkspacePreview.ts`, which reads the thread's shared workspace state

Provides:
- A Preview launcher for a thread that has a preview; clicking it starts a preview that is closed
- The pinned Preview panel while the preview is not stopped, is being started or failed to start; closing it stops the preview
- The whole-window view while the app tab is active

Facts:
- Viewing a thread does not start a preview: only a click here (or elsewhere, the agent) does

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PreviewAppView.tsx`](PreviewAppView.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](PreviewBody.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](useWorkspacePreview.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadPreview`](#interface-useThreadPreview) | function | ×1 | ×1 | The preview for the file panel: its pinned tab and, while open, its whole-window view, and its button. Nothing for a… | `src/frontend/features/pi/useThreadPreview.tsx:62-68` |

<a id="interface-useThreadPreview"></a>

**`useThreadPreview`** · `src/frontend/features/pi/useThreadPreview.tsx:62-68` · function · ×1 files · ×1 uses

```tsx
export function useThreadPreview(threadId: string): ReactNode
```

The preview for the file panel: its pinned tab and, while open, its whole-window view, and its button. Nothing for a thread without a preview.
