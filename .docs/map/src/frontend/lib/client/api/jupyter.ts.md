# `src/frontend/lib/client/api/jupyter.ts`

Backend calls that list, start and shut down the Jupyter kernel of a notebook.

Consumes:
- Backend routes under `/api/jupyter`, called through the untyped request helpers

Provides:
- The kernel environments available to a notebook, and the running kernel to connect to

Invariants:
- A notebook is addressed by its absolute path and has at most one kernel

Facts:
- Starting the kernel name that already runs reuses it; another name replaces the running kernel
- The domain types come from the backend's schema, but the untyped calls only assert them: the compiler does not notice a route that answers another type
- Shutdown succeeds whether or not a kernel runs

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/jupyter.ts`](../../domain/jupyter.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchKernelSpecs`](#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/client/api/jupyter.ts:7-9` |
| [`shutdownKernel`](#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/client/api/jupyter.ts:17-19` |
| [`startKernel`](#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/client/api/jupyter.ts:12-14` |

<a id="interface-fetchKernelSpecs"></a>

**`fetchKernelSpecs`** · `src/frontend/lib/client/api/jupyter.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

<a id="interface-shutdownKernel"></a>

**`shutdownKernel`** · `src/frontend/lib/client/api/jupyter.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function shutdownKernel(path: string): Promise<void>
```

Shut the kernel of the notebook at `path` down, whether or not one runs.

<a id="interface-startKernel"></a>

**`startKernel`** · `src/frontend/lib/client/api/jupyter.ts:12-14` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.
