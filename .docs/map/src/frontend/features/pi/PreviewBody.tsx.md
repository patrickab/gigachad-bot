# `src/frontend/features/pi/PreviewBody.tsx`

The body of a thread workspace's preview (contract thread-workspaces), for the desktop's panel and whole-window view…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](useWorkspacePreview.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](../mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewBody`](#interface-PreviewBody) | function | ×3 | ×3 | The preview's state, or its frame once ready; a new `reloadRound` loads the frame again. | `src/frontend/features/pi/PreviewBody.tsx:45-85` |
| [`isFramed`](#interface-isFramed) | function | ×2 | ×2 |  | `src/frontend/features/pi/PreviewBody.tsx:40-42` |
| [`Centered`](#interface-Centered) | function | ×1 | ×2 |  | `src/frontend/features/pi/PreviewBody.tsx:32-34` |
| [`PreviewActions`](#interface-PreviewActions) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PreviewBody.tsx:18-25` |
| [`PreviewProps`](#interface-PreviewProps) | interface | ×1 | ×2 |  | `src/frontend/features/pi/PreviewBody.tsx:27-30` |

<a id="interface-PreviewBody"></a>

**`PreviewBody`** · `src/frontend/features/pi/PreviewBody.tsx:45-85` · function · ×3 files · ×3 uses

```tsx
export function PreviewBody({ preview, actions, reloadRound = 0 }: { preview: WorkspacePreview; actions: PreviewStart; reloadRound?: number })
```

The preview's state, or its frame once ready; a new `reloadRound` loads the frame again.

<a id="interface-isFramed"></a>

**`isFramed`** · `src/frontend/features/pi/PreviewBody.tsx:40-42` · function · ×2 files · ×2 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

<a id="interface-Centered"></a>

**`Centered`** · `src/frontend/features/pi/PreviewBody.tsx:32-34` · function · ×1 files · ×2 uses

```tsx
export function Centered({ children }: { children: ReactNode })
```

<a id="interface-PreviewActions"></a>

**`PreviewActions`** · `src/frontend/features/pi/PreviewBody.tsx:18-25` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewActions extends PreviewStart
```

<a id="interface-PreviewProps"></a>

**`PreviewProps`** · `src/frontend/features/pi/PreviewBody.tsx:27-30` · interface · ×1 files · ×2 uses

```tsx
export interface PreviewProps
```
