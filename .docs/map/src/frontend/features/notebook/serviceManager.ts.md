# `src/frontend/features/notebook/serviceManager.ts`

`@jupyterlab/services` pointed at the backend's Jupyter proxy; the real token stays on the backend.

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createNotebookServiceManager`](#interface-createNotebookServiceManager) | function | ×1 | ×1 | `@jupyterlab/services` pointed at the backend's Jupyter proxy: same API as a Jupyter server, the real token stays on… | `src/frontend/features/notebook/serviceManager.ts:7-24` |

<a id="interface-createNotebookServiceManager"></a>

**`createNotebookServiceManager`** · `src/frontend/features/notebook/serviceManager.ts:7-24` · function · ×1 files · ×1 uses

```ts
export function createNotebookServiceManager(): ServiceManager
```

`@jupyterlab/services` pointed at the backend's Jupyter proxy: same API as a Jupyter server, the real token stays on the backend.
