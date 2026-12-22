# `src/frontend/features/memory/MemoryWindow.tsx`

The Memory window (sidebar's memory button): the host's user memory as topic tree and open topic, edited by hand. State…

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/memory/MemoryChrome.tsx`](MemoryChrome.tsx.md)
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
