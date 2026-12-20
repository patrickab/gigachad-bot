# `src/frontend/features/notebook/useNotebookKernel.ts`

The kernel of a notebook: lists environments and starts the default one, or reuses the backend's running kernel.

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/jupyter.ts`](../../lib/domain/jupyter.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useNotebookKernel`](#interface-useNotebookKernel) | function | ×1 | ×1 | The kernel of the notebook at `path`: lists the environments and starts the default one, or reuses the kernel the… | `src/frontend/features/notebook/useNotebookKernel.ts:29-69` |

<a id="interface-useNotebookKernel"></a>

**`useNotebookKernel`** · `src/frontend/features/notebook/useNotebookKernel.ts:29-69` · function · ×1 files · ×1 uses

```ts
export function useNotebookKernel(path: string, enabled: boolean): NotebookKernel
```

The kernel of the notebook at `path`: lists the environments and starts the default one, or reuses the kernel the backend already runs for the path.
The kernel outlives the editor, `useKernelShutdown` ends it with the tab. Nothing starts until `enabled`: a notebook that fails to load gets no kernel.
