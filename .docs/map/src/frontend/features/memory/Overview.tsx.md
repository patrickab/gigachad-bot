# `src/frontend/features/memory/Overview.tsx`

?

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Overview`](#interface-Overview) | function | ×1 | ×1 | The listed level: at the root a section per memory_store, else the one memory_store or directory. Rows open nested… | `src/frontend/features/memory/Overview.tsx:12-33` |

<a id="interface-Overview"></a>

**`Overview`** · `src/frontend/features/memory/Overview.tsx:12-33` · function · ×1 files · ×1 uses

```tsx
export function Overview({ sections, showHeadings, onOpenLocation, onOpenPage }: {
  sections: MemorySection[]
  showHeadings: boolean
  onOpenLocation: (location: MemoryLocation) => void
  onOpenPage: (memoryStore: string, path: string) => void
})
```

The listed level: at the root a section per memory_store, else the one memory_store or directory. Rows open nested levels, memories and documents.
