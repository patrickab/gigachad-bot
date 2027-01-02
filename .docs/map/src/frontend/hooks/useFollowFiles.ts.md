# `src/frontend/hooks/useFollowFiles.ts`

React hook that reports changes to a set of files and folders, whoever made them, except moves of stored documents

Open documents and builds have to react when an agent, a shell, another device or another view of this device edits a file. This hook joins the sources of such changes: the disk watch for absolute paths, and for documents the backend stores under keys the sync feed and this device's own announcements.

Consumes:
- The data layer's disk file watch and its change notifications

Provides:
- A callback per changed file that is in the set or inside a followed folder
- With neither files nor folders it neither watches nor subscribes, so it opens no connection

Invariants:
- Only absolute paths are handed to the disk watch; stored keys rely on the sync feed and on announcements
- A share link's visitor must open no connection, so the return for empty sets stays before any subscription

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
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/hooks/useFollowedFile.ts`](useFollowedFile.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](useLatexBuild.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](useRootFileDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFollowFiles`](#interface-useFollowFiles) | function | ×7 | ×7 | Call `onChange` with the path of every file in `files`, or inside `folders`, that changes: absolute paths on disk or… | `src/frontend/hooks/useFollowFiles.ts:15-35` |

<a id="interface-useFollowFiles"></a>

**`useFollowFiles`** · `src/frontend/hooks/useFollowFiles.ts:15-35` · function · ×7 files · ×7 uses

```ts
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void
```

Call `onChange` with the path of every file in `files`, or inside `folders`, that changes: absolute paths on disk or stored keys.

- Every watched file and folder is also reported once when its watch starts and once per reconnect, changed or not
- Without files and folders it opens no connection, which a share link's visitor must not
- A change made by this device can report too, so compare what is read with what is shown
