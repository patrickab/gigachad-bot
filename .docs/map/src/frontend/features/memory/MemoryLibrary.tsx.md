# `src/frontend/features/memory/MemoryLibrary.tsx`

A memory-store plugin as a library: the overview of its topics, one per line, a topic with subtopics as a section…

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/EditorPage.tsx`](../../components/ui/EditorPage.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/PageChrome.tsx`](../../components/ui/PageChrome.tsx.md)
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
| [`MemoryLibrary`](#interface-MemoryLibrary) | function | ×0 | ×0 | The topics of `source` as an overview; `shownTopic` is the one on screen beside it. | `src/frontend/features/memory/MemoryLibrary.tsx:21-30` |
| [`MemoryTopic`](#interface-MemoryTopic) | function | ×0 | ×0 | One topic of `source` as a page to edit, the content beside the overview. | `src/frontend/features/memory/MemoryLibrary.tsx:33-47` |

<a id="interface-MemoryLibrary"></a>

**`MemoryLibrary`** · `src/frontend/features/memory/MemoryLibrary.tsx:21-30` · function · ×0 files · ×0 uses

```tsx
export function MemoryLibrary({ source, isShown, shownTopic, onOpen }: { source: MemoryStoreSource; isShown: boolean; shownTopic: string | null; onOpen: (topic: string) => void })
```

The topics of `source` as an overview; `shownTopic` is the one on screen beside it.

<a id="interface-MemoryTopic"></a>

**`MemoryTopic`** · `src/frontend/features/memory/MemoryLibrary.tsx:33-47` · function · ×0 files · ×0 uses

```tsx
export function MemoryTopic({ source, topic, isShown }: { source: MemoryStoreSource; topic: string; isShown: boolean })
```

One topic of `source` as a page to edit, the content beside the overview.
