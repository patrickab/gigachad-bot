# `src/frontend/features/pi/ThreadPreviewPanel.tsx`

The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running.

Consumes:
- The workspace preview and the caller's actions (start, close, open as app)
- The shared preview body, which draws the preview's state or its frame

Provides:
- The pinned Preview tab with the preview's address, a reload and open-as-app
- A note instead of a second frame while the preview is shown as the app

State:
- Only the count of reloads

Facts:
- Reload remounts the frame instead of calling into it, so it works whatever the preview's origin

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](PreviewBody.tsx.md)

## Imported by

- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_TAB_ID`](#interface-PREVIEW_TAB_ID) | constant | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:16` |
| [`PreviewTab`](#interface-PreviewTab) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:34-40` |
| [`ThreadPreviewPanel`](#interface-ThreadPreviewPanel) | function | ×0 | ×0 | The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app. | `src/frontend/features/pi/ThreadPreviewPanel.tsx:19-32` |

<a id="interface-PREVIEW_TAB_ID"></a>

**`PREVIEW_TAB_ID`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:16` · constant · ×1 files · ×1 uses

```tsx
export const PREVIEW_TAB_ID
```

<a id="interface-PreviewTab"></a>

**`PreviewTab`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:34-40` · function · ×1 files · ×1 uses

```tsx
export function PreviewTab(props: PreviewProps & { isShownAsApp: boolean })
```

<a id="interface-ThreadPreviewPanel"></a>

**`ThreadPreviewPanel`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:19-32` · function · ×0 files · ×0 uses

```tsx
export function ThreadPreviewPanel({ preview, actions, isShownAsApp }: PreviewProps & { isShownAsApp: boolean })
```

The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app.
