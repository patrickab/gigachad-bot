# `src/frontend/features/threads/PreviewBody.tsx`

Shows a thread workspace's preview: its frame once it runs, else its state with a start button and what went wrong.…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/AppPreviewFrame.tsx`](../../components/content/AppPreviewFrame.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/features/threads/previewPick.ts`](previewPick.ts.md)
- [`src/frontend/features/threads/useWorkspacePreview.ts`](useWorkspacePreview.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](../mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../pi/useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewBody`](#interface-PreviewBody) | function | ×3 | ×3 |  | `src/frontend/features/threads/PreviewBody.tsx:118-126` |
| [`isFramed`](#interface-isFramed) | function | ×2 | ×2 |  | `src/frontend/features/threads/PreviewBody.tsx:61-63` |
| [`Centered`](#interface-Centered) | function | ×1 | ×2 |  | `src/frontend/features/threads/PreviewBody.tsx:37-39` |
| [`PreviewActions`](#interface-PreviewActions) | interface | ×1 | ×3 |  | `src/frontend/features/threads/PreviewBody.tsx:21-30` |
| [`PreviewProps`](#interface-PreviewProps) | interface | ×1 | ×1 |  | `src/frontend/features/threads/PreviewBody.tsx:32-35` |
| [`useDataReplacement`](#interface-useDataReplacement) | function | ×1 | ×1 | Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`. | `src/frontend/features/threads/PreviewBody.tsx:46-59` |

<a id="interface-PreviewBody"></a>

**`PreviewBody`** · `src/frontend/features/threads/PreviewBody.tsx:118-126` · function · ×3 files · ×3 uses

```tsx
export function PreviewBody(props: PreviewBodyProps)
```

<a id="interface-isFramed"></a>

**`isFramed`** · `src/frontend/features/threads/PreviewBody.tsx:61-63` · function · ×2 files · ×2 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

<a id="interface-Centered"></a>

**`Centered`** · `src/frontend/features/threads/PreviewBody.tsx:37-39` · function · ×1 files · ×2 uses

```tsx
export function Centered({ children }: { children: ReactNode })
```

<a id="interface-PreviewActions"></a>

**`PreviewActions`** · `src/frontend/features/threads/PreviewBody.tsx:21-30` · interface · ×1 files · ×3 uses

```tsx
export interface PreviewActions extends PreviewStart
```

<a id="interface-PreviewProps"></a>

**`PreviewProps`** · `src/frontend/features/threads/PreviewBody.tsx:32-35` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewProps
```

<a id="interface-useDataReplacement"></a>

**`useDataReplacement`** · `src/frontend/features/threads/PreviewBody.tsx:46-59` · function · ×1 files · ×1 uses

```tsx
export function useDataReplacement(actions: PreviewStart): { ask: () => void; dialog: ReactNode }
```

Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`.
