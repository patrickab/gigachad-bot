# `src/frontend/lib/client/state/fileEvents.ts`

Tells editors and lists when a file moved, changed, was deleted or is no longer open, on this or another device.

File changes come from several sources: this page, the feed of other devices' changes and the watcher of disk files. Subscribers listen here once instead of to each source. A device here is one loaded page, so another tab of the same browser is another device.

Consumes:
- The change feed's document events from other devices
- Announcements by this page and by the disk file watcher

Provides:
- Subscriptions for moves, changes, removals and closes, each returning its unsubscribe

Invariants:
- A change, move or deletion this device makes reaches the subscribers only when it is announced here, by the code that made it or by the disk watcher: its own change events are filtered out of the feed

State:
- The listener sets, in module memory

Facts:
- A deletion on another device reaches change listeners as well as removal listeners
- A move is announced before any tab follows the new path
- Closed means the last tab showing the file left it, not that its editor is hidden; this is local to the page
- A removal's path can be a folder

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/streams/changes.ts`](../streams/changes.ts.md)

## Imported by

- [`src/frontend/lib/client/api/references.ts`](../api/references.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/documentChanges.ts`](documentChanges.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/streams/fileWatch.ts`](../streams/fileWatch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`onFileMove`](#interface-onFileMove) | function | ×8 | ×9 | Call `listener` for every file moved on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:24-33` |
| [`announceFileChange`](#interface-announceFileChange) | function | ×5 | ×6 | Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events… | `src/frontend/lib/client/state/fileEvents.ts:36-38` |
| [`onFileRemoval`](#interface-onFileRemoval) | function | ×5 | ×5 | Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:62-71` |
| [`onFileChange`](#interface-onFileChange) | function | ×2 | ×2 | Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:41-54` |
| [`announceFileClosed`](#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:74-76` |
| [`announceFileMove`](#interface-announceFileMove) | function | ×1 | ×3 | Tell every `onFileMove` listener that this device moved a file. Call it before any tab follows the new path. | `src/frontend/lib/client/state/fileEvents.ts:19-21` |
| [`announceFileRemoval`](#interface-announceFileRemoval) | function | ×1 | ×1 | Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). | `src/frontend/lib/client/state/fileEvents.ts:57-59` |
| [`onFileClosed`](#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the… | `src/frontend/lib/client/state/fileEvents.ts:79-82` |
| [`FileMove`](#interface-FileMove) | interface | ×0 | ×0 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/client/state/fileEvents.ts:6-9` |

<a id="interface-onFileMove"></a>

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:24-33` · function · ×8 files · ×9 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved on any device. Returns the unsubscribe.

<a id="interface-announceFileChange"></a>

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:36-38` · function · ×5 files · ×6 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events never come back.

<a id="interface-onFileRemoval"></a>

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:62-71` · function · ×5 files · ×5 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe.

<a id="interface-onFileChange"></a>

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:41-54` · function · ×2 files · ×2 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe.

<a id="interface-announceFileClosed"></a>

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

<a id="interface-announceFileMove"></a>

**`announceFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:19-21` · function · ×1 files · ×3 uses

```ts
export function announceFileMove(move: FileMove): void
```

Tell every `onFileMove` listener that this device moved a file. Call it before any tab follows the new path.

<a id="interface-announceFileRemoval"></a>

**`announceFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function announceFileRemoval(path: string): void
```

Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder).

<a id="interface-onFileClosed"></a>

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the unsubscribe.

<a id="interface-FileMove"></a>

**`FileMove`** · `src/frontend/lib/client/state/fileEvents.ts:6-9` · interface · ×0 files · ×0 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.
