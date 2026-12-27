# `src/frontend/features/memory/MemoryWindow.tsx`

The window where the user reads and hand-edits what the assistant remembers about them, by topic.
Entry: Memory window

Opened from the sidebar's memory button. It switches between the topic tree and one open topic, and shows load and save errors in a dismissible line at the bottom.

Consumes:
- The Memory window's state hook, which owns all reading and writing

Provides:
- Escape goes from a topic back to the tree, and closes the window from there

Facts:
- The topic view is keyed by topic, so a half-typed edit does not carry over to another topic
- When loading failed and there is nothing to show, the error line replaces the loading indicator

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PageChrome.tsx`](../../components/ui/PageChrome.tsx.md)
- [`src/frontend/features/memory/MemoryPage.tsx`](MemoryPage.tsx.md)
- [`src/frontend/features/memory/Overview.tsx`](Overview.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryViewer.tsx`](MemoryViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryWindow`](#interface-MemoryWindow) | function | ×0 | ×0 | The topic tree, or the open topic with its facts. | `src/frontend/features/memory/MemoryWindow.tsx:15-51` |

<a id="interface-MemoryWindow"></a>

**`MemoryWindow`** · `src/frontend/features/memory/MemoryWindow.tsx:15-51` · function · ×0 files · ×0 uses

```tsx
export function MemoryWindow({ onClose }: { onClose: () => void })
```

The topic tree, or the open topic with its facts.
