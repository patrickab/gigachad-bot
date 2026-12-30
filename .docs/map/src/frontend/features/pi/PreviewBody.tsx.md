# `src/frontend/features/pi/PreviewBody.tsx`

Draws a session's app preview, as a sandboxed frame or as its starting, stopped or failed state.

The desktop's preview tab and whole-window view and the phone's full-screen view share it, so the app and its errors look the same in all three.

Consumes:
- The workspace preview answer (state, url, error) and the caller's start action
- The preview gate's copy page of `src/backend/preview_gate.py`: its path `COPY_PATH` and the message types must match on both sides

Provides:
- An iframe of the preview URL once ready, reloaded by remounting when the caller's reload round changes
- Start buttons and the error log for stopped and failed previews
- A preview opened as a copy loads through that page, and without it after a timeout

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/AppPreviewFrame.tsx`](../../components/content/AppPreviewFrame.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/features/pi/previewPick.ts`](previewPick.ts.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](useWorkspacePreview.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](../mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewBody`](#interface-PreviewBody) | function | ×3 | ×3 | A new `reloadRound` loads the frame again; with `pick` the user points at an element of the page. | `src/frontend/features/pi/PreviewBody.tsx:75-115` |
| [`isFramed`](#interface-isFramed) | function | ×2 | ×3 |  | `src/frontend/features/pi/PreviewBody.tsx:42-44` |
| [`Centered`](#interface-Centered) | function | ×1 | ×2 |  | `src/frontend/features/pi/PreviewBody.tsx:34-36` |
| [`PreviewActions`](#interface-PreviewActions) | interface | ×1 | ×3 |  | `src/frontend/features/pi/PreviewBody.tsx:18-27` |
| [`PreviewProps`](#interface-PreviewProps) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PreviewBody.tsx:29-32` |

<a id="interface-PreviewBody"></a>

**`PreviewBody`** · `src/frontend/features/pi/PreviewBody.tsx:75-115` · function · ×3 files · ×3 uses

```tsx
export function PreviewBody({ preview, actions, reloadRound = 0, pick = null }: { preview: WorkspacePreview; actions: PreviewStart; reloadRound?: number; pick?: PickRequest | null })
```

A new `reloadRound` loads the frame again; with `pick` the user points at an element of the page.

<a id="interface-isFramed"></a>

**`isFramed`** · `src/frontend/features/pi/PreviewBody.tsx:42-44` · function · ×2 files · ×3 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

<a id="interface-Centered"></a>

**`Centered`** · `src/frontend/features/pi/PreviewBody.tsx:34-36` · function · ×1 files · ×2 uses

```tsx
export function Centered({ children }: { children: ReactNode })
```

<a id="interface-PreviewActions"></a>

**`PreviewActions`** · `src/frontend/features/pi/PreviewBody.tsx:18-27` · interface · ×1 files · ×3 uses

```tsx
export interface PreviewActions extends PreviewStart
```

<a id="interface-PreviewProps"></a>

**`PreviewProps`** · `src/frontend/features/pi/PreviewBody.tsx:29-32` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewProps
```
