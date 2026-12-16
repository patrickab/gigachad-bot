# `src/frontend/features/memory/memoryUtils.ts`

?

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)
- [`src/frontend/features/memory/Overview.tsx`](Overview.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryLocation`](#interface-MemoryLocation) | interface | ×2 | ×13 | A level of the memory window: the root when `memoryStore` is empty, else a memory_store or one of its directories. | `src/frontend/features/memory/memoryUtils.ts:5-8` |
| [`ROOT_LOCATION`](#interface-ROOT_LOCATION) | constant | ×1 | ×1 |  | `src/frontend/features/memory/memoryUtils.ts:10` |
| [`childLabel`](#interface-childLabel) | function | ×1 | ×1 | Breadcrumb label of `child` opened from `parent`, without the part `parent` already names. | `src/frontend/features/memory/memoryUtils.ts:19-23` |
| [`formatUpdated`](#interface-formatUpdated) | function | ×1 | ×2 | Relative "Updated ..." label of a timestamp, "Empty" without one. | `src/frontend/features/memory/memoryUtils.ts:33-45` |
| [`locationLabel`](#interface-locationLabel) | function | ×1 | ×1 | Breadcrumb label of a location: `gigachad-bot/memory-store-v1 / map`, `Memory` for the root. | `src/frontend/features/memory/memoryUtils.ts:13-16` |
| [`newestFirst`](#interface-newestFirst) | function | ×1 | ×2 | Active facts newest `updated` first; ties keep their order. | `src/frontend/features/memory/memoryUtils.ts:26-28` |

<a id="interface-MemoryLocation"></a>

**`MemoryLocation`** · `src/frontend/features/memory/memoryUtils.ts:5-8` · interface · ×2 files · ×13 uses

```ts
export interface MemoryLocation
```

A level of the memory window: the root when `memoryStore` is empty, else a memory_store or one of its directories.

<a id="interface-ROOT_LOCATION"></a>

**`ROOT_LOCATION`** · `src/frontend/features/memory/memoryUtils.ts:10` · constant · ×1 files · ×1 uses

```ts
export const ROOT_LOCATION: MemoryLocation
```

<a id="interface-childLabel"></a>

**`childLabel`** · `src/frontend/features/memory/memoryUtils.ts:19-23` · function · ×1 files · ×1 uses

```ts
export function childLabel(parent: MemoryLocation, child: MemoryLocation): string
```

Breadcrumb label of `child` opened from `parent`, without the part `parent` already names.

<a id="interface-formatUpdated"></a>

**`formatUpdated`** · `src/frontend/features/memory/memoryUtils.ts:33-45` · function · ×1 files · ×2 uses

```ts
export function formatUpdated(iso: string | null): string
```

Relative "Updated ..." label of a timestamp, "Empty" without one.

<a id="interface-locationLabel"></a>

**`locationLabel`** · `src/frontend/features/memory/memoryUtils.ts:13-16` · function · ×1 files · ×1 uses

```ts
export function locationLabel(location: MemoryLocation): string
```

Breadcrumb label of a location: `gigachad-bot/memory-store-v1 / map`, `Memory` for the root.

<a id="interface-newestFirst"></a>

**`newestFirst`** · `src/frontend/features/memory/memoryUtils.ts:26-28` · function · ×1 files · ×2 uses

```ts
export function newestFirst(facts: Fact[]): Fact[]
```

Active facts newest `updated` first; ties keep their order.
