# `src/frontend/features/memory/MemoryLibrary.tsx`

The Memory window's views: a searchable list of topics, and one topic's description and facts to edit

Consumes:
- The memory library hook, which reads and changes the user's memory

Provides:
- The topic overview with search and creation of topics
- A topic page to edit its descriptor and add, edit or delete facts

Facts:
- A new topic needs both a path and a descriptor
- A fact's edit hands the hook the new text together with the text the user saw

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
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/snapMemoryView.tsx`](snapMemoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryLibrary`](#interface-MemoryLibrary) | function | ×0 | ×0 |  | `src/frontend/features/memory/MemoryLibrary.tsx:18-27` |
| [`MemoryTopic`](#interface-MemoryTopic) | function | ×0 | ×0 |  | `src/frontend/features/memory/MemoryLibrary.tsx:29-40` |

<a id="interface-MemoryLibrary"></a>

**`MemoryLibrary`** · `src/frontend/features/memory/MemoryLibrary.tsx:18-27` · function · ×0 files · ×0 uses

```tsx
export function MemoryLibrary({ isShown, shownTopic, onOpen }: { isShown: boolean; shownTopic: string | null; onOpen: (topic: string) => void })
```

<a id="interface-MemoryTopic"></a>

**`MemoryTopic`** · `src/frontend/features/memory/MemoryLibrary.tsx:29-40` · function · ×0 files · ×0 uses

```tsx
export function MemoryTopic({ topic, isShown }: { topic: string; isShown: boolean })
```
