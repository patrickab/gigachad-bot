# `src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../canvas/CanvasToolbar.tsx.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureViewPicker`](#interface-ArchitectureViewPicker) | function | ×1 | ×1 | Adds to a saved view from the whole model, grouped by the file declaring each element. "Add all" frames a file's… | `src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx:12-64` |

<a id="interface-ArchitectureViewPicker"></a>

**`ArchitectureViewPicker`** · `src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx:12-64` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureViewPicker({ elements, shown, onInclude }: {
  elements: ArchitectureElement[]
  shown: ArchitectureViewNode[]
  onInclude: (elements: string[], descendants: boolean) => void
})
```

Adds to a saved view from the whole model, grouped by the file declaring each
element. "Add all" frames a file's systems with everything inside them.
