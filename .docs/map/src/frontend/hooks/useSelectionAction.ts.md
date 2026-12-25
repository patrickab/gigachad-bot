# `src/frontend/hooks/useSelectionAction.ts`

React hook that tracks the text selected inside a container, for a floating action beside the selection

Consumes:
- A caller-supplied reader that turns the container's current selection into a value, or rejects it with null

Provides:
- The interpreted selection, cleared when it collapses and on scroll or resize, which would strand the floating action

Facts:
- By default a release counts only when the selection changed since the last one, so clicking a scrollbar does not read again
- A rejected read keeps the previous value by default but clears it in live mode
- Scroll is caught in the capture phase, so scrolling any nested element clears the selection too

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)

## Imported by

- [`src/frontend/components/content/PassageComments.tsx`](../components/content/PassageComments.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../features/editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSelectionAction`](#interface-useSelectionAction) | function | ×4 | ×4 | The text selection inside `containerRef` as `read` interprets it, for a floating action such as `SelectionBubble`. | `src/frontend/hooks/useSelectionAction.ts:19-57` |
| [`lastLineBounds`](#interface-lastLineBounds) | function | ×2 | ×2 | Bounds of the last line `range` selects, where a floating action goes. | `src/frontend/hooks/useSelectionAction.ts:7-9` |

<a id="interface-useSelectionAction"></a>

**`useSelectionAction`** · `src/frontend/hooks/useSelectionAction.ts:19-57` · function · ×4 files · ×4 uses

```ts
export function useSelectionAction<T>(
  containerRef: RefObject<HTMLElement | null>,
  read: (container: HTMLElement) => T | null,
  { live = false }: { live?: boolean } = {},
): { selected: T | null; clear: () => void }
```

The text selection inside `containerRef` as `read` interprets it, for a floating action such as `SelectionBubble`.

- Captured on pointer or key release inside the container
- Default: only a selection changed since the last capture counts, so a click that keeps it (a scrollbar) does not re-read, and a release `read` rejects keeps the previous value
- `live`: every selection change and every release re-reads, and a rejected read clears
- Cleared when the selection collapses, and on scroll or resize, which would strand the action

<a id="interface-lastLineBounds"></a>

**`lastLineBounds`** · `src/frontend/hooks/useSelectionAction.ts:7-9` · function · ×2 files · ×2 uses

```ts
export function lastLineBounds(range: Range): DOMRect
```

Bounds of the last line `range` selects, where a floating action goes.
