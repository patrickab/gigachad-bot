# `src/frontend/features/memory/MemoryPage.tsx`

?

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/memory/EditableText.tsx`](EditableText.tsx.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentPage`](#interface-DocumentPage) | function | ×1 | ×1 | A document, read-only, rendered as markdown. | `src/frontend/features/memory/MemoryPage.tsx:53-59` |
| [`MemoryPage`](#interface-MemoryPage) | function | ×1 | ×1 | A memory: its description and active facts, newest first, all editable in place. | `src/frontend/features/memory/MemoryPage.tsx:10-50` |

<a id="interface-DocumentPage"></a>

**`DocumentPage`** · `src/frontend/features/memory/MemoryPage.tsx:53-59` · function · ×1 files · ×1 uses

```tsx
export function DocumentPage({ text }: { text: string })
```

A document, read-only, rendered as markdown.

<a id="interface-MemoryPage"></a>

**`MemoryPage`** · `src/frontend/features/memory/MemoryPage.tsx:10-50` · function · ×1 files · ×1 uses

```tsx
export function MemoryPage({ description, facts, onDescribe, onAdd, onUpdate, onRetire }: {
  description: string
  facts: Fact[]
  onDescribe: (description: string) => void
  onAdd: (text: string) => void
  onUpdate: (id: string, text: string) => void
  onRetire: (id: string) => void
})
```

A memory: its description and active facts, newest first, all editable in place.
