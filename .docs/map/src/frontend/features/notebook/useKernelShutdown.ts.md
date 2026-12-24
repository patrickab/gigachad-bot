# `src/frontend/features/notebook/useKernelShutdown.ts`

Stops a notebook's kernel once its last tab closes, for the whole app.

A kernel (the process that runs a notebook's cells) outlives the editor on purpose, so something must end it. This hook does so when a file is closed, deleted or replaced in its last tab.

Consumes:
- The client data layer's file-closed event, fired when no tab holds the file any more

Provides:
- Kernel shutdown for every `.ipynb` path that is closed

Invariants:
- Mounted once at app level and not in the editor, else it misses notebooks whose editor was already unmounted

Facts:
- Switching tabs or reloading the page does not stop the kernel, the backend's idle cull ends it then
- On a rename the backend moves the kernel first, so the shutdown of the old path finds none
- Shutdown errors are swallowed

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useKernelShutdown`](#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab… | `src/frontend/features/notebook/useKernelShutdown.ts:14-18` |

<a id="interface-useKernelShutdown"></a>

**`useKernelShutdown`** · `src/frontend/features/notebook/useKernelShutdown.ts:14-18` · function · ×1 files · ×1 uses

```ts
export function useKernelShutdown(): void
```

Shut the kernel of a notebook down when its last tab lets go of it: the tab closed, the file was deleted or the tab opened another file.

- Mounted once for the app, so it also hears the closing of a notebook whose editor was already unmounted (its tab stayed, showing the chat)
- A rename moves the kernel on the backend first, so the old path then has none to shut down
- An editor that goes away with its tab still open (switching tabs, reloading the page) leaves the kernel to the backend's idle cull
