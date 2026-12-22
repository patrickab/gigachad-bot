# `src/frontend/features/pi/ThreadPreviewPanel.tsx`

A thread workspace's live preview as the `Preview` pinned tab of the tab's file panel (`PinnedPanel`, a portal),…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewActions`](#interface-PreviewActions) | interface | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:24-32` |
| [`PreviewBody`](#interface-PreviewBody) | function | ×1 | ×1 | The preview's state, or its frame once ready. | `src/frontend/features/pi/ThreadPreviewPanel.tsx:48-88` |
| [`PreviewTab`](#interface-PreviewTab) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:104-110` |
| [`ThreadPreviewPanel`](#interface-ThreadPreviewPanel) | function | ×0 | ×0 | The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app. | `src/frontend/features/pi/ThreadPreviewPanel.tsx:91-102` |

<a id="interface-PreviewActions"></a>

**`PreviewActions`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:24-32` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewActions
```

<a id="interface-PreviewBody"></a>

**`PreviewBody`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:48-88` · function · ×1 files · ×1 uses

```tsx
export function PreviewBody({ preview, actions }: PreviewProps)
```

The preview's state, or its frame once ready.

<a id="interface-PreviewTab"></a>

**`PreviewTab`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:104-110` · function · ×1 files · ×1 uses

```tsx
export function PreviewTab(props: PreviewProps & { isShownAsApp: boolean })
```

<a id="interface-ThreadPreviewPanel"></a>

**`ThreadPreviewPanel`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:91-102` · function · ×0 files · ×0 uses

```tsx
export function ThreadPreviewPanel({ preview, actions, isShownAsApp }: PreviewProps & { isShownAsApp: boolean })
```

The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app.
