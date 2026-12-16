# `src/frontend/features/notebook/NotebookToolbar.tsx`

?

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/navigation/TopBar.tsx`](../navigation/TopBar.tsx.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../navigation/TopBarSlots.tsx.md)
- [`src/frontend/lib/domain/jupyter.ts`](../../lib/domain/jupyter.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookToolbar`](#interface-NotebookToolbar) | function | ×1 | ×1 | Run, interrupt, restart and add-cell buttons plus the kernel picker, in the top bar's `center` slot. | `src/frontend/features/notebook/NotebookToolbar.tsx:54-69` |

<a id="interface-NotebookToolbar"></a>

**`NotebookToolbar`** · `src/frontend/features/notebook/NotebookToolbar.tsx:54-69` · function · ×1 files · ×1 uses

```tsx
export function NotebookToolbar({ notebookId, specs, kernelName, kernelFailed, onSelectKernel, onRestartKernel }: NotebookToolbarProps)
```

Run, interrupt, restart and add-cell buttons plus the kernel picker, in the top bar's `center` slot.
