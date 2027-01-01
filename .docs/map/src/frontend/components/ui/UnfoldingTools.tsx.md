# `src/frontend/components/ui/UnfoldingTools.tsx`

A toolbar button that unfolds further tools sideways, for those rarely needed.

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ToolbarButtons.tsx`](ToolbarButtons.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/ShapeTools.tsx`](../../features/editor/canvas/diagram/ShapeTools.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnfoldingTools`](#interface-UnfoldingTools) | function | ×3 | ×6 | `opensTo` is the side the tools unfold to: left for a button at the right end of its bar. | `src/frontend/components/ui/UnfoldingTools.tsx:10-29` |

<a id="interface-UnfoldingTools"></a>

**`UnfoldingTools`** · `src/frontend/components/ui/UnfoldingTools.tsx:10-29` · function · ×3 files · ×6 uses

```tsx
export function UnfoldingTools({ icon: Icon, label, isOpen, onToggle, opensTo = "right", children }: {
  icon: LucideIcon
  label: string
  isOpen: boolean
  onToggle: () => void
  opensTo?: "left" | "right"
  children: ReactNode
})
```

`opensTo` is the side the tools unfold to: left for a button at the right end of its bar.
