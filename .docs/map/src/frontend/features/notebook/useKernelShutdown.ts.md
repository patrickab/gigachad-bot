# `src/frontend/features/notebook/useKernelShutdown.ts`

Has the backend stop a notebook's kernel once its last tab in the app window closes.

A kernel (the process that runs a notebook's cells) outlives the editor on purpose, so something must end it. This hook asks the backend to do so when a file is closed, deleted or replaced in its last tab.

Consumes:
- The client data layer's file-closed event, fired when no tab of this app window has the file as its own content any more; a notebook in a tab's file panel and tabs on other devices do not count

Provides:
- A kernel shutdown request for every `.ipynb` path that event names

Invariants:
- Mounted once at app level and not in the editor, else it misses notebooks whose editor was already unmounted

Facts:
- Switching tabs or reloading the page does not stop the kernel, the backend's idle cull ends it then
- On a rename the backend moves the kernel first, so the shutdown of the old path finds none
- Shutdown errors are swallowed
- An editor that goes away while its tab stays open ends nothing: the backend's idle cull does

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useKernelShutdown`](#interface-useKernelShutdown) | function | ×1 | ×1 | Shut the kernel of a notebook down when its last tab lets go of it. Mount it once for the app, not in the editor, which… | `src/frontend/features/notebook/useKernelShutdown.ts:11-15` |

<a id="interface-useKernelShutdown"></a>

**`useKernelShutdown`** · `src/frontend/features/notebook/useKernelShutdown.ts:11-15` · function · ×1 files · ×1 uses

```ts
export function useKernelShutdown(): void
```

Shut the kernel of a notebook down when its last tab lets go of it. Mount it once for the app, not in the editor, which can go
away while the tab stays.
