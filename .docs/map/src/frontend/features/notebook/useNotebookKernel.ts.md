# `src/frontend/features/notebook/useNotebookKernel.ts`

Has the backend start or reuse the kernel of an open notebook and lets the user switch to another environment.

A kernel is the process that runs a notebook's cells, the backend keeps one per notebook path. The notebook editor uses this hook to get its id and the list of environments for the kernel picker.

Consumes:
- The backend's kernel list and start calls, addressed by the notebook's path

Provides:
- The running kernel's id, null while starting or after a failure
- A switch to another environment that resolves to its spec, or null when it failed

Invariants:
- No kernel starts until the caller enables it, so a notebook that fails to load gets none

State:
- Environments, current kernel and error in React state, per mounted editor

Facts:
- The path is read from a ref: a rename must not list environments or start a kernel again
- It never stops a kernel on unmount, `useKernelShutdown.ts` does that when the last tab closes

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
