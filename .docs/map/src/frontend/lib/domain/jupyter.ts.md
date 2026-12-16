# `src/frontend/lib/domain/jupyter.ts`

One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](../../features/notebook/useNotebookKernel.ts.md)
- [`src/frontend/lib/backend/api/jupyter.ts`](../backend/api/jupyter.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KernelSpecs`](#interface-KernelSpecs) | interface | ×3 | ×7 |  | `src/frontend/lib/domain/jupyter.ts:10-14` |
| [`KernelSpecInfo`](#interface-KernelSpecInfo) | interface | ×2 | ×2 | One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`. | `src/frontend/lib/domain/jupyter.ts:2-8` |
| [`RunningKernel`](#interface-RunningKernel) | interface | ×1 | ×2 | The kernel the backend runs for one notebook path. | `src/frontend/lib/domain/jupyter.ts:17-20` |

<a id="interface-KernelSpecs"></a>

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:10-14` · interface · ×3 files · ×7 uses

```ts
export interface KernelSpecs
```

<a id="interface-KernelSpecInfo"></a>

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:2-8` · interface · ×2 files · ×2 uses

```ts
export interface KernelSpecInfo
```

One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`.

<a id="interface-RunningKernel"></a>

**`RunningKernel`** · `src/frontend/lib/domain/jupyter.ts:17-20` · interface · ×1 files · ×2 uses

```ts
export interface RunningKernel
```

The kernel the backend runs for one notebook path.
