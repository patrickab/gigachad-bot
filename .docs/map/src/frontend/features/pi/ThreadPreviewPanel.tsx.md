# `src/frontend/features/pi/ThreadPreviewPanel.tsx`

The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running.

Consumes:
- The workspace preview and the caller's actions (start, replace data, close, open as app, take a picked element)
- The shared preview body, which draws the preview's state or its frame and asks before data is replaced

Provides:
- The pinned Preview tab with the preview's address and buttons to point at an element for the agent, reload, replace the data by a fresh copy and open as app
- A note instead of a second frame while the preview is shown as the app

State:
- The count of reloads, whether the user is pointing at an element, and whether the page turned out not to support that

Facts:
- Reload remounts the frame instead of calling into it, so it works whatever the preview's origin
- The buttons that act on the page show only while a page is framed and no data replacement is under way; replace data only for a preview that copies the development data
- Escape pressed in the app ends pointing at an element, since the framed page never hears it while the keyboard stays in the app

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/threads/PreviewBody.tsx`](../threads/PreviewBody.tsx.md)
- [`src/frontend/features/threads/previewPick.ts`](../threads/previewPick.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_TAB_ID`](#interface-PREVIEW_TAB_ID) | constant | ×1 | ×4 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:13` |
| [`PreviewTab`](#interface-PreviewTab) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:57-63` |
| [`ThreadPreviewPanel`](#interface-ThreadPreviewPanel) | function | ×0 | ×0 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:18-55` |

<a id="interface-PREVIEW_TAB_ID"></a>

**`PREVIEW_TAB_ID`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:13` · constant · ×1 files · ×4 uses

```tsx
export const PREVIEW_TAB_ID
```

<a id="interface-PreviewTab"></a>

**`PreviewTab`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:57-63` · function · ×1 files · ×1 uses

```tsx
export function PreviewTab(props: PanelProps)
```

<a id="interface-ThreadPreviewPanel"></a>

**`ThreadPreviewPanel`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:18-55` · function · ×0 files · ×0 uses

```tsx
export function ThreadPreviewPanel({ preview, actions, pageRound, isShownAsApp }: PanelProps)
```
