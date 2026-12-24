# `src/frontend/features/memory/MemoryPage.tsx`

An open topic in the Memory window: its description and facts, which the user edits, adds and deletes in place.

Consumes:
- Descriptor and facts already ordered by the caller

Provides:
- Hands every edit to the caller; it stores nothing itself

Facts:
- Facts show in the order given: newest-first sorting happens in the window's state, not here

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/features/memory/EditableText.tsx`](EditableText.tsx.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryPage`](#interface-MemoryPage) | function | ×1 | ×1 | A topic: its one-line descriptor and facts, all editable in place. | `src/frontend/features/memory/MemoryPage.tsx:10-50` |

<a id="interface-MemoryPage"></a>

**`MemoryPage`** · `src/frontend/features/memory/MemoryPage.tsx:10-50` · function · ×1 files · ×1 uses

```tsx
export function MemoryPage({ descriptor, facts, onDescribe, onAdd, onUpdate, onRemove }: {
  descriptor: string
  facts: TopicFact[]
  onDescribe: (descriptor: string) => void
  onAdd: (text: string) => void
  onUpdate: (id: string, text: string) => void
  onRemove: (id: string) => void
})
```

A topic: its one-line descriptor and facts, all editable in place.
