# `src/frontend/features/pi/useThreadPreview.tsx`

Puts a session's app preview into the agent tab: its panel tab, its buttons and the whole-window view.

A thread can work in its own workspace, a separate checkout, of which the backend can run a preview. Starting and keeping it alive is done by the preview hooks this file uses.

Consumes:
- The preview read and the start and stop controls of `useWorkspacePreview.ts`

Provides:
- A Preview launcher in the file panel and an eye button for the composer row, for a thread that has a preview; both start a stopped one
- The pinned Preview panel while the preview is not stopped, is being started or failed to start; closing it stops the preview
- The whole-window view while the app tab is active

Facts:
- Viewing a thread does not start a preview: a click does, or the agent's browser
- The panel also appears when the agent started the preview, since it follows the preview's state

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PreviewAppView.tsx`](PreviewAppView.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](PreviewBody.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](useWorkspacePreview.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../hooks/usePlainKeys.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadPreview`](#interface-useThreadPreview) | function | ×1 | ×1 | The thread's preview; every part shows nothing for a thread without one. `onPicked` stays the same between renders. | `src/frontend/features/pi/useThreadPreview.tsx:101-111` |
| [`ThreadPreview`](#interface-ThreadPreview) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadPreview.tsx:91-98` |

<a id="interface-useThreadPreview"></a>

**`useThreadPreview`** · `src/frontend/features/pi/useThreadPreview.tsx:101-111` · function · ×1 files · ×1 uses

```tsx
export function useThreadPreview(threadId: string, onPicked: PreviewActions["onPicked"]): ThreadPreview
```

The thread's preview; every part shows nothing for a thread without one. `onPicked` stays the same between renders.

<a id="interface-ThreadPreview"></a>

**`ThreadPreview`** · `src/frontend/features/pi/useThreadPreview.tsx:91-98` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadPreview
```
