# `src/frontend/features/memory/MemoryWindow.tsx`

?

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/memory/MemoryChrome.tsx`](MemoryChrome.tsx.md)
- [`src/frontend/features/memory/MemoryPage.tsx`](MemoryPage.tsx.md)
- [`src/frontend/features/memory/Overview.tsx`](Overview.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryViewer.tsx`](MemoryViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryWindow`](#interface-MemoryWindow) | function | ×0 | ×0 | Browser over the memory root: memory_stores, directories, memories and documents. Esc goes back one level, at the root… | `src/frontend/features/memory/MemoryWindow.tsx:14-52` |

<a id="interface-MemoryWindow"></a>

**`MemoryWindow`** · `src/frontend/features/memory/MemoryWindow.tsx:14-52` · function · ×0 files · ×0 uses

```tsx
export function MemoryWindow({ onClose }: { onClose: () => void })
```

Browser over the memory root: memory_stores, directories, memories and documents. Esc goes back one level, at the root it closes.
