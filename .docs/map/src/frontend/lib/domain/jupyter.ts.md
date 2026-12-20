# `src/frontend/lib/domain/jupyter.ts`

Wire shapes of the Jupyter kernel routes (`/api/jupyter`): the frontend's names for the generated schema types…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/notebook/useNotebookKernel.ts`](../../features/notebook/useNotebookKernel.ts.md)
- [`src/frontend/lib/client/api/jupyter.ts`](../client/api/jupyter.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KernelSpecs`](#interface-KernelSpecs) | type | ×3 | ×7 | `default`: the spec a notebook opens with when it names none. | `src/frontend/lib/domain/jupyter.ts:11` |
| [`KernelSpecInfo`](#interface-KernelSpecInfo) | type | ×2 | ×2 | One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel… | `src/frontend/lib/domain/jupyter.ts:8` |
| [`RunningKernel`](#interface-RunningKernel) | type | ×1 | ×2 | The kernel the backend runs for one notebook path. | `src/frontend/lib/domain/jupyter.ts:14` |

<a id="interface-KernelSpecs"></a>

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:11` · type · ×3 files · ×7 uses

```ts
export type KernelSpecs
```

`default`: the spec a notebook opens with when it names none.

<a id="interface-KernelSpecInfo"></a>

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:8` · type · ×2 files · ×2 uses

```ts
export type KernelSpecInfo
```

One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first.

<a id="interface-RunningKernel"></a>

**`RunningKernel`** · `src/frontend/lib/domain/jupyter.ts:14` · type · ×1 files · ×2 uses

```ts
export type RunningKernel
```

The kernel the backend runs for one notebook path.
