# `src/frontend/features/memory/MemoryLibrary.tsx`

A memory-store plugin as a library: an overview of its topics, and one topic as a page to edit. A source that takes no…

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/EditorPage.tsx`](../../components/ui/EditorPage.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/Spinner.tsx`](../../components/ui/Spinner.tsx.md)
- [`src/frontend/features/memory/EditableText.tsx`](EditableText.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](snapMemoryView.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/snapMemoryView.tsx`](snapMemoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryLibrary`](#interface-MemoryLibrary) | function | ×0 | ×0 |  | `src/frontend/features/memory/MemoryLibrary.tsx:20-29` |
| [`MemoryTopic`](#interface-MemoryTopic) | function | ×0 | ×0 |  | `src/frontend/features/memory/MemoryLibrary.tsx:31-45` |

<a id="interface-MemoryLibrary"></a>

**`MemoryLibrary`** · `src/frontend/features/memory/MemoryLibrary.tsx:20-29` · function · ×0 files · ×0 uses

```tsx
export function MemoryLibrary({ source, isShown, shownTopic, onOpen }: { source: MemoryStoreSource; isShown: boolean; shownTopic: string | null; onOpen: (topic: string) => void })
```

<a id="interface-MemoryTopic"></a>

**`MemoryTopic`** · `src/frontend/features/memory/MemoryLibrary.tsx:31-45` · function · ×0 files · ×0 uses

```tsx
export function MemoryTopic({ source, topic, isShown }: { source: MemoryStoreSource; topic: string; isShown: boolean })
```
