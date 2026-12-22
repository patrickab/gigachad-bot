# `src/frontend/features/memory/useMemoryLibrary.ts`

The Memory window's state over the host's user memory (memory-store's user_memory plugin, through the backend relay):…

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useMemoryLibrary`](#interface-useMemoryLibrary) | function | ×1 | ×1 | The topic tree and the open topic, with hand edits. | `src/frontend/features/memory/useMemoryLibrary.ts:29-157` |
| [`MemoryPage`](#interface-MemoryPage) | type | ×0 | ×0 |  | `src/frontend/features/memory/useMemoryLibrary.ts:17` |
| [`WINDOW_EDIT_REASON`](#interface-WINDOW_EDIT_REASON) | constant | ×0 | ×0 | The `why` every hand edit records: the plugin keeps it with the change. | `src/frontend/features/memory/useMemoryLibrary.ts:13` |

<a id="interface-useMemoryLibrary"></a>

**`useMemoryLibrary`** · `src/frontend/features/memory/useMemoryLibrary.ts:29-157` · function · ×1 files · ×1 uses

```ts
export function useMemoryLibrary()
```

The topic tree and the open topic, with hand edits.

- Edits show at once and are written in order, one batch at a time; once no write is pending the open topic, or the
  tree when none is open, is read again
- A removal waits out the undo window, undo brings the fact back; a read meanwhile keeps the fact hidden
- A failed edit (e.g. a `conflict` with a change made elsewhere) shows its message as the window's error

<a id="interface-MemoryPage"></a>

**`MemoryPage`** · `src/frontend/features/memory/useMemoryLibrary.ts:17` · type · ×0 files · ×0 uses

```ts
export type MemoryPage
```

<a id="interface-WINDOW_EDIT_REASON"></a>

**`WINDOW_EDIT_REASON`** · `src/frontend/features/memory/useMemoryLibrary.ts:13` · constant · ×0 files · ×0 uses

```ts
export const WINDOW_EDIT_REASON
```

The `why` every hand edit records: the plugin keeps it with the change.
