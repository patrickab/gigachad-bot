# `src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RemoveReferenceDialog`](#interface-RemoveReferenceDialog) | function | ×1 | ×1 | Asks whether elements just removed from a saved view should leave the model too; Enter and Escape come from… | `src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx:8-29` |

<a id="interface-RemoveReferenceDialog"></a>

**`RemoveReferenceDialog`** · `src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx:8-29` · function · ×1 files · ×1 uses

```tsx
export function RemoveReferenceDialog({ elements, onAnswer }: {
  elements: ArchitectureElement[]
  onAnswer: (remove: boolean) => void
})
```

Asks whether elements just removed from a saved view should leave the model too; Enter and Escape come from `useRemoveFromViewOffer`.
