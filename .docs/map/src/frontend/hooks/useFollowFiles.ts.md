# `src/frontend/hooks/useFollowFiles.ts`

Calls back with every changed file of a watch set: disk files through the file watch, stored keys through the change…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/RawFileView.tsx`](../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/hooks/useLatexBuild.ts`](useLatexBuild.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](useRootFileDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFollowFiles`](#interface-useFollowFiles) | function | ×6 | ×6 | Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it. | `src/frontend/hooks/useFollowFiles.ts:16-34` |

<a id="interface-useFollowFiles"></a>

**`useFollowFiles`** · `src/frontend/hooks/useFollowFiles.ts:16-34` · function · ×6 files · ×6 uses

```ts
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void
```

Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it.

- Absolute paths are watched on disk, stored keys are not watched and hear the sync feed's change events
- A folder reports the changed file inside it, and once per reconnect its own path
- A change made by this device can report too, so compare what is read with what is shown
- The latest `onChange` is always called and the arrays may be fresh each render, only their content decides what is watched
