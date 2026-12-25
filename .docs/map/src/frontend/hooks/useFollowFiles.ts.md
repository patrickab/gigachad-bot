# `src/frontend/hooks/useFollowFiles.ts`

React hook that reports changes to a set of files and folders, whoever made them, except moves of stored documents

Open documents and builds have to react when an agent, a shell, another device or another view of this device edits a file. This hook joins the sources of such changes: the disk watch for absolute paths, and for documents the backend stores under keys the sync feed and this device's own announcements.

Consumes:
- The data layer's disk file watch and its change notifications

Provides:
- A callback per changed file that is in the set or inside a followed folder

Invariants:
- Only absolute paths are handed to the disk watch; stored keys rely on the sync feed and on announcements

Facts:
- The sync feed leaves out this device's own writes: a stored document written here is reported only when the writer announces it
- Changes made by this device can be reported too, so callers must compare what they read with what they show
- A file or folder on disk is also reported by its own path once the backend starts to watch it, changed or not, and once per reconnect
- The path arrays may be new on every render: only their content decides what is watched

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/RawFileView.tsx`](../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](../features/editor/diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/hooks/useLatexBuild.ts`](useLatexBuild.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](useRootFileDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFollowFiles`](#interface-useFollowFiles) | function | ×7 | ×7 | Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it. | `src/frontend/hooks/useFollowFiles.ts:17-35` |

<a id="interface-useFollowFiles"></a>

**`useFollowFiles`** · `src/frontend/hooks/useFollowFiles.ts:17-35` · function · ×7 files · ×7 uses

```ts
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void
```

Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it.

- Absolute paths are watched on disk, stored keys are not watched and hear the sync feed's change events and `announceFileChange`
- A folder reports the changed file inside it, and its own path once it is watched and once per reconnect
- A change made by this device can report too, so compare what is read with what is shown
- The latest `onChange` is always called and the arrays may be fresh each render, only their content decides what is watched
