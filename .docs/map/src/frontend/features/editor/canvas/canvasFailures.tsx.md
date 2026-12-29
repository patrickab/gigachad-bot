# `src/frontend/features/editor/canvas/canvasFailures.tsx`

Keeps the latest failed action of a drawing canvas and shows it where it belongs.

Consumes:
- The action's cause of failure, turned into a message

Provides:
- One failure at a time, placed at the canvas, the add menu or one attachment, with a dismiss button
- A success clears only a failure that was already shown when the action began

State:
- The shown failure, per canvas, in React state

Facts:
- A failure reported while another action ran stays after that action succeeds, since the user may not have read it

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](attachments/useCanvasScreenshot.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BeginCanvasAction`](#interface-BeginCanvasAction) | type | ×3 | ×3 |  | `src/frontend/features/editor/canvas/canvasFailures.tsx:22` |
| [`CanvasFailureLine`](#interface-CanvasFailureLine) | function | ×3 | ×3 |  | `src/frontend/features/editor/canvas/canvasFailures.tsx:46-53` |
| [`CanvasFailure`](#interface-CanvasFailure) | interface | ×2 | ×2 |  | `src/frontend/features/editor/canvas/canvasFailures.tsx:12-15` |
| [`CanvasActionPlace`](#interface-CanvasActionPlace) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/canvasFailures.tsx:10` |
| [`useCanvasFailures`](#interface-useCanvasFailures) | function | ×1 | ×1 | The latest failure of a canvas's actions, until it is dismissed or an action started after it succeeds. | `src/frontend/features/editor/canvas/canvasFailures.tsx:25-44` |

<a id="interface-BeginCanvasAction"></a>

**`BeginCanvasAction`** · `src/frontend/features/editor/canvas/canvasFailures.tsx:22` · type · ×3 files · ×3 uses

```tsx
export type BeginCanvasAction
```

<a id="interface-CanvasFailureLine"></a>

**`CanvasFailureLine`** · `src/frontend/features/editor/canvas/canvasFailures.tsx:46-53` · function · ×3 files · ×3 uses

```tsx
export function CanvasFailureLine({ failure, onDismiss, className }: { failure: CanvasFailure; onDismiss: () => void; className?: string })
```

<a id="interface-CanvasFailure"></a>

**`CanvasFailure`** · `src/frontend/features/editor/canvas/canvasFailures.tsx:12-15` · interface · ×2 files · ×2 uses

```tsx
export interface CanvasFailure
```

<a id="interface-CanvasActionPlace"></a>

**`CanvasActionPlace`** · `src/frontend/features/editor/canvas/canvasFailures.tsx:10` · type · ×1 files · ×1 uses

```tsx
export type CanvasActionPlace
```

<a id="interface-useCanvasFailures"></a>

**`useCanvasFailures`** · `src/frontend/features/editor/canvas/canvasFailures.tsx:25-44` · function · ×1 files · ×1 uses

```tsx
export function useCanvasFailures()
```

The latest failure of a canvas's actions, until it is dismissed or an action started after it succeeds.
