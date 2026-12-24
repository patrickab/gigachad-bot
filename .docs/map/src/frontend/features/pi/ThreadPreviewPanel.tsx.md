# `src/frontend/features/pi/ThreadPreviewPanel.tsx`

The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running.

Shows the app as the thread's worktree currently builds it, beside the conversation. It says when the preview is starting, stopped or failed, offers to start it again, and can hand it over to the full-window view.

Consumes:
- The workspace preview from the thread's shared state (contract thread-workspaces): state, address and last error
- Actions from the caller to start the preview and to open it as the app

Provides:
- The preview's body, reused by the full-window view so both show the same states
- The pinned Preview tab, placed after the browser tab

Invariants:
- The frame's sandbox permissions are meant to equal those of the factory's task preview

State:
- Only the count of reloads; the preview's own state comes from the caller

Facts:
- Reload remounts the frame instead of calling into it, so it works whatever the preview's origin
- After an automatic restart the last crash stays readable in a folded block above the frame
- While the preview is shown as the app the panel holds a note instead of a second frame
- A preview without an address in any state but starting or stopped shows as failed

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
| [`PreviewBody`](#interface-PreviewBody) | function | ×1 | ×1 | The preview's state, or its frame once ready; a new `reloadRound` loads the frame again. | `src/frontend/features/pi/ThreadPreviewPanel.tsx:52-92` |
| [`PreviewTab`](#interface-PreviewTab) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPreviewPanel.tsx:110-116` |
| [`ThreadPreviewPanel`](#interface-ThreadPreviewPanel) | function | ×0 | ×0 | The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app. | `src/frontend/features/pi/ThreadPreviewPanel.tsx:95-108` |

<a id="interface-PreviewActions"></a>

**`PreviewActions`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:24-32` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewActions
```

<a id="interface-PreviewBody"></a>

**`PreviewBody`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:52-92` · function · ×1 files · ×1 uses

```tsx
export function PreviewBody({ preview, actions, reloadRound = 0 }: PreviewProps & { reloadRound?: number })
```

The preview's state, or its frame once ready; a new `reloadRound` loads the frame again.

<a id="interface-PreviewTab"></a>

**`PreviewTab`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:110-116` · function · ×1 files · ×1 uses

```tsx
export function PreviewTab(props: PreviewProps & { isShownAsApp: boolean })
```

<a id="interface-ThreadPreviewPanel"></a>

**`ThreadPreviewPanel`** · `src/frontend/features/pi/ThreadPreviewPanel.tsx:95-108` · function · ×0 files · ×0 uses

```tsx
export function ThreadPreviewPanel({ preview, actions, isShownAsApp }: PreviewProps & { isShownAsApp: boolean })
```

The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app.
