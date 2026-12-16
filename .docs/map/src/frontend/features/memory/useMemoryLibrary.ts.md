# `src/frontend/features/memory/useMemoryLibrary.ts`

?

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)
- [`src/frontend/features/memory/Overview.tsx`](Overview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemorySection`](#interface-MemorySection) | interface | ×1 | ×2 | One listed level: the root shows a section per top-level memory_store, any other location one section. | `src/frontend/features/memory/useMemoryLibrary.ts:11-13` |
| [`useMemoryLibrary`](#interface-useMemoryLibrary) | function | ×1 | ×1 | Browse the memory root and edit the open memory. | `src/frontend/features/memory/useMemoryLibrary.ts:38-166` |
| [`MemoryPage`](#interface-MemoryPage) | type | ×0 | ×0 |  | `src/frontend/features/memory/useMemoryLibrary.ts:15-17` |

<a id="interface-MemorySection"></a>

**`MemorySection`** · `src/frontend/features/memory/useMemoryLibrary.ts:11-13` · interface · ×1 files · ×2 uses

```ts
export interface MemorySection extends MemoryLocation
```

One listed level: the root shows a section per top-level memory_store, any other location one section.

<a id="interface-useMemoryLibrary"></a>

**`useMemoryLibrary`** · `src/frontend/features/memory/useMemoryLibrary.ts:38-166` · function · ×1 files · ×1 uses

```ts
export function useMemoryLibrary()
```

Browse the memory root and edit the open memory.

- Edits show at once and are written in order, one batch at a time; the memory is read again once no write is pending
- A retire waits out the undo window, undo brings the fact back; a read meanwhile keeps the fact hidden

<a id="interface-MemoryPage"></a>

**`MemoryPage`** · `src/frontend/features/memory/useMemoryLibrary.ts:15-17` · type · ×0 files · ×0 uses

```ts
export type MemoryPage
```
