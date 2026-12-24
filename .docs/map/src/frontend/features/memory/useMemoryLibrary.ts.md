# `src/frontend/features/memory/useMemoryLibrary.ts`

State of the Memory window: reads topics and facts and writes the user's hand edits back in order.

The user memory lives on the host in the memory store and is reached through the backend. Edits show at once and are written one batch after another; once nothing is waiting, the shown view is read again so it ends up matching the store.

Consumes:
- The user memory's read and edit calls through the backend
- The app-wide undo-delete queue, which delays removals

Provides:
- Optimistic edits written strictly in the order they were made, except removals, which join the queue only when their undo window ends
- Removals that can be undone until their undo window ends, which another deletion or hiding the page does early
- Failed edits, e.g. a conflict with a change made elsewhere, as an error text; a failed removal shows in the undo-delete notice instead

Invariants:
- A batch is built when it runs, not when it is queued: only then is the stored id of a just-added fact known
- A fact waiting out its undo window stays hidden even when a read still returns it
- Reads apply only while the view they were made for is still shown

State:
- Tree, open topic, its page and the error in component state
- The write queue, the pending count and the map from local to stored fact ids, for the lifetime of the window

Facts:
- A fact update sends the text the user saw as expectation, so the store can detect that it changed meanwhile
- A new fact carries a local id until the topic is read again, so its removal is tracked under both ids
- A failed write does not stop the queue; the re-read afterwards discards its optimistic change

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
