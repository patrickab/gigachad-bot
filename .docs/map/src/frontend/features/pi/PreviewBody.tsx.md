# `src/frontend/features/pi/PreviewBody.tsx`

Draws a session's app preview, as a sandboxed frame or as its starting, stopped or failed state.

The desktop's preview tab and whole-window view and the phone's full-screen view share it, so the app and its errors look the same in all three.

Consumes:
- The workspace preview answer (state, url, error, data notice, whether it copies the development data) and the caller's start and replace-data actions
- The preview gate's copy page of `src/backend/preview_gate.py`: its path `COPY_PATH` and the message types must match on both sides

Provides:
- An iframe of the preview URL once ready, reloaded by remounting when the caller's reload round changes
- A start button for a stopped or failed preview, and the error log of a failed one
- The notice about replaced data above every state, apart from the error
- The confirmation asked before the preview's data is replaced, for its own controls and the preview tab's; a failed preview that copies data offers to start with fresh data
- A preview opened as a copy loads through that page, and without it after a timeout

Facts:
- While the data is being replaced it reads as starting and shows no frame, since the page still there is about to go
- The confirmation is in the top layer because the preview shown as the app lies above every dialog

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/AppPreviewFrame.tsx`](../../components/content/AppPreviewFrame.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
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
| [`PreviewBody`](#interface-PreviewBody) | function | ×3 | ×3 |  | `src/frontend/features/pi/PreviewBody.tsx:118-126` |
| [`isFramed`](#interface-isFramed) | function | ×2 | ×2 |  | `src/frontend/features/pi/PreviewBody.tsx:61-63` |
| [`Centered`](#interface-Centered) | function | ×1 | ×2 |  | `src/frontend/features/pi/PreviewBody.tsx:37-39` |
| [`PreviewActions`](#interface-PreviewActions) | interface | ×1 | ×3 |  | `src/frontend/features/pi/PreviewBody.tsx:21-30` |
| [`PreviewProps`](#interface-PreviewProps) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PreviewBody.tsx:32-35` |
| [`useDataReplacement`](#interface-useDataReplacement) | function | ×1 | ×1 | Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`. | `src/frontend/features/pi/PreviewBody.tsx:46-59` |

<a id="interface-PreviewBody"></a>

**`PreviewBody`** · `src/frontend/features/pi/PreviewBody.tsx:118-126` · function · ×3 files · ×3 uses

```tsx
export function PreviewBody(props: PreviewBodyProps)
```

<a id="interface-isFramed"></a>

**`isFramed`** · `src/frontend/features/pi/PreviewBody.tsx:61-63` · function · ×2 files · ×2 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

<a id="interface-Centered"></a>

**`Centered`** · `src/frontend/features/pi/PreviewBody.tsx:37-39` · function · ×1 files · ×2 uses

```tsx
export function Centered({ children }: { children: ReactNode })
```

<a id="interface-PreviewActions"></a>

**`PreviewActions`** · `src/frontend/features/pi/PreviewBody.tsx:21-30` · interface · ×1 files · ×3 uses

```tsx
export interface PreviewActions extends PreviewStart
```

<a id="interface-PreviewProps"></a>

**`PreviewProps`** · `src/frontend/features/pi/PreviewBody.tsx:32-35` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewProps
```

<a id="interface-useDataReplacement"></a>

**`useDataReplacement`** · `src/frontend/features/pi/PreviewBody.tsx:46-59` · function · ×1 files · ×1 uses

```tsx
export function useDataReplacement(actions: PreviewStart): { ask: () => void; dialog: ReactNode }
```

Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`.
