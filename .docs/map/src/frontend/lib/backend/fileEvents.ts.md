# `src/frontend/lib/backend/fileEvents.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/syncStream.ts`](syncStream.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](../../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../../features/editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/useKernelShutdown.ts`](../../features/notebook/useKernelShutdown.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/lib/backend/fileWatch.ts`](fileWatch.ts.md)
- [`src/frontend/lib/backend/resources.ts`](resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`onFileMove`](#interface-onFileMove) | function | ×4 | ×4 | Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event).… | `src/frontend/lib/backend/fileEvents.ts:24-33` |
| [`announceFileChange`](#interface-announceFileChange) | function | ×3 | ×4 | Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk,… | `src/frontend/lib/backend/fileEvents.ts:36-38` |
| [`announceFileRemoval`](#interface-announceFileRemoval) | function | ×2 | ×2 | Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never… | `src/frontend/lib/backend/fileEvents.ts:57-59` |
| [`onFileChange`](#interface-onFileChange) | function | ×2 | ×2 | Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another… | `src/frontend/lib/backend/fileEvents.ts:41-54` |
| [`onFileRemoval`](#interface-onFileRemoval) | function | ×2 | ×2 | Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by… | `src/frontend/lib/backend/fileEvents.ts:62-71` |
| [`FileMove`](#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/backend/fileEvents.ts:6-9` |
| [`announceFileClosed`](#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/backend/fileEvents.ts:74-76` |
| [`announceFileMove`](#interface-announceFileMove) | function | ×1 | ×1 | Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path. | `src/frontend/lib/backend/fileEvents.ts:19-21` |
| [`onFileClosed`](#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened… | `src/frontend/lib/backend/fileEvents.ts:79-82` |

<a id="interface-onFileMove"></a>

**`onFileMove`** · `src/frontend/lib/backend/fileEvents.ts:24-33` · function · ×4 files · ×4 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event). Returns the unsubscribe.

<a id="interface-announceFileChange"></a>

**`announceFileChange`** · `src/frontend/lib/backend/fileEvents.ts:36-38` · function · ×3 files · ×4 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk, and this device announces its own changes through the backend (their change events never come back).

<a id="interface-announceFileRemoval"></a>

**`announceFileRemoval`** · `src/frontend/lib/backend/fileEvents.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function announceFileRemoval(path: string): void
```

Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never come back.

<a id="interface-onFileChange"></a>

**`onFileChange`** · `src/frontend/lib/backend/fileEvents.ts:41-54` · function · ×2 files · ×2 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another device, through the backend, on disk (file watcher), or announced by this device. Returns the unsubscribe.

<a id="interface-onFileRemoval"></a>

**`onFileRemoval`** · `src/frontend/lib/backend/fileEvents.ts:62-71` · function · ×2 files · ×2 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by another one (a `delete` change event). Returns the unsubscribe.

<a id="interface-FileMove"></a>

**`FileMove`** · `src/frontend/lib/backend/fileEvents.ts:6-9` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

<a id="interface-announceFileClosed"></a>

**`announceFileClosed`** · `src/frontend/lib/backend/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

<a id="interface-announceFileMove"></a>

**`announceFileMove`** · `src/frontend/lib/backend/fileEvents.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function announceFileMove(move: FileMove): void
```

Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path.

<a id="interface-onFileClosed"></a>

**`onFileClosed`** · `src/frontend/lib/backend/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened another file. A file only hidden (its editor closed in a tab that still holds it) is not closed. Returns the unsubscribe.
