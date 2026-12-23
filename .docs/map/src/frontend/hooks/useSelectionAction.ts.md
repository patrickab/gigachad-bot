# `src/frontend/hooks/useSelectionAction.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../features/editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSelectionAction`](#interface-useSelectionAction) | function | ×3 | ×3 | The text selection inside `containerRef` as `read` interprets it, for a floating action such as `SelectionBubble`. | `src/frontend/hooks/useSelectionAction.ts:14-52` |

<a id="interface-useSelectionAction"></a>

**`useSelectionAction`** · `src/frontend/hooks/useSelectionAction.ts:14-52` · function · ×3 files · ×3 uses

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
