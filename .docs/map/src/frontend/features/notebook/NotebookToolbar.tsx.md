# `src/frontend/features/notebook/NotebookToolbar.tsx`

The notebook's controls, in the top bar or file panel header: run, interrupt, restart, add cell, kernel picker.

Consumes:
- Kernel status and cell commands from the global store of `@datalayer/jupyter-react`, addressed by notebook id
- Kernel environments, chosen kernel and failure flag from its host, the notebook editor

Provides:
- Kernel selection and restart requests, which it only reports to its host

Invariants:
- The notebook id must equal the id the notebook component was mounted with, the store is looked up by it

Facts:
- It renders into the nearest `center` slot, not where it is placed in the tree: the tab's top bar, or the panel's header for a notebook in the file panel; without such a slot it shows nothing
- The kernel name truncates when room is short, the buttons keep their size
- Run buttons are enabled only while the kernel is idle, so no second run can be queued from here once the kernel reports busy
- An environment without ipykernel is still offered, marked as needing the install

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/UnfoldingTools.tsx`](../../components/ui/UnfoldingTools.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/lib/domain/jupyter.ts`](../../lib/domain/jupyter.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookToolbar`](#interface-NotebookToolbar) | function | ×1 | ×1 | Renders into the nearest `center` slot: of a top bar or of a panel's header. Without one it shows nowhere. | `src/frontend/features/notebook/NotebookToolbar.tsx:56-74` |

<a id="interface-NotebookToolbar"></a>

**`NotebookToolbar`** · `src/frontend/features/notebook/NotebookToolbar.tsx:56-74` · function · ×1 files · ×1 uses

```tsx
export function NotebookToolbar({ notebookId, specs, kernelName, kernelFailed, onSelectKernel, onRestartKernel }: NotebookToolbarProps)
```

Renders into the nearest `center` slot: of a top bar or of a panel's header. Without one it shows nowhere.
