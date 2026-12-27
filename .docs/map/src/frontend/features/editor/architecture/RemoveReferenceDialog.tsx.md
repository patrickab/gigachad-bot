# `src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`

Dialog asking whether elements just removed from a saved view should be deleted from the model too.

Consumes:
- The elements in question, whose declaring files it names in the question

Provides:
- The user's answer; a click outside the dialog counts as keeping them

Facts:
- Enter comes from the hook that makes the offer and means remove whatever holds the focus; Escape keeps them
- It takes the focus onto the row of answers, not onto one of them
- It is portaled to the page body, outside the window and its ancestors, so none of them can confine its fixed overlay

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](ArchitectureMenu.tsx.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RemoveReferenceDialog`](#interface-RemoveReferenceDialog) | function | ×1 | ×1 | Asks whether elements just removed from a saved view should leave the model too; Enter and Escape come from… | `src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx:10-24` |

<a id="interface-RemoveReferenceDialog"></a>

**`RemoveReferenceDialog`** · `src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx:10-24` · function · ×1 files · ×1 uses

```tsx
export function RemoveReferenceDialog({ elements, onAnswer }: {
  elements: ArchitectureElement[]
  onAnswer: (remove: boolean) => void
})
```

Asks whether elements just removed from a saved view should leave the model too; Enter and Escape come from `useRemoveFromViewOffer`.
