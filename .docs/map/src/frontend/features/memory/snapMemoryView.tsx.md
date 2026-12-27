# `src/frontend/features/memory/snapMemoryView.tsx`

The adapter that makes a memory-store plugin a tool of the left sidebar, and the user's memory, the first of them.

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](MemoryLibrary.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](MemoryLibrary.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryStoreSource`](#interface-MemoryStoreSource) | interface | ×2 | ×3 | What a memory-store plugin answers. Must stay the same object: a new one reads everything again. | `src/frontend/features/memory/snapMemoryView.tsx:19-24` |
| [`defineMemoryStoreView`](#interface-defineMemoryStoreView) | function | ×0 | ×0 | An overview of the plugin behind `source` with a button in the sidebar's head; a topic opens beside the tab as content… | `src/frontend/features/memory/snapMemoryView.tsx:27-59` |
| [`userMemoryView`](#interface-userMemoryView) | constant | ×0 | ×0 |  | `src/frontend/features/memory/snapMemoryView.tsx:61-68` |

<a id="interface-MemoryStoreSource"></a>

**`MemoryStoreSource`** · `src/frontend/features/memory/snapMemoryView.tsx:19-24` · interface · ×2 files · ×3 uses

```tsx
export interface MemoryStoreSource
```

What a memory-store plugin answers. Must stay the same object: a new one reads everything again.

<a id="interface-defineMemoryStoreView"></a>

**`defineMemoryStoreView`** · `src/frontend/features/memory/snapMemoryView.tsx:27-59` · function · ×0 files · ×0 uses

```tsx
export function defineMemoryStoreView({ kind, noun, title, icon, source, order }: {
  /** Stored with the open view: never rename it. */
  kind: string
  noun: string
  title: string
  icon: LucideIcon
  source: MemoryStoreSource
  order: SidebarTool["order"]
}): SnapViewKind
```

An overview of the plugin behind `source` with a button in the sidebar's head; a topic opens beside the tab as content of its own kind.

<a id="interface-userMemoryView"></a>

**`userMemoryView`** · `src/frontend/features/memory/snapMemoryView.tsx:61-68` · constant · ×0 files · ×0 uses

```tsx
export const userMemoryView
```
