# `src/frontend/features/memory/Overview.tsx`

The Memory window's start view: the tree of remembered topics and the form that creates a new one.

Consumes:
- The topic tree, with subtopics nested under their parents

Provides:
- Opening a topic and creating one, both handed to the caller

Facts:
- A topic is created by its full slash-separated path, e.g. `coding/python`, and needs a one-line descriptor

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Overview`](#interface-Overview) | function | ×1 | ×1 | The whole topic tree; a row opens its topic, "New topic" creates one. | `src/frontend/features/memory/Overview.tsx:16-40` |

<a id="interface-Overview"></a>

**`Overview`** · `src/frontend/features/memory/Overview.tsx:16-40` · function · ×1 files · ×1 uses

```tsx
export function Overview({ tree, onOpenTopic, onCreateTopic }: {
  tree: TopicNode[]
  onOpenTopic: (path: string) => void
  onCreateTopic: (path: string, descriptor: string) => void
})
```

The whole topic tree; a row opens its topic, "New topic" creates one.
