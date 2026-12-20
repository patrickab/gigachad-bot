# `src/frontend/features/memory`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`EditableText.tsx`](memory/EditableText.tsx.md)               | ? |
| [`MemoryChrome.tsx`](memory/MemoryChrome.tsx.md)               | ? |
| [`MemoryPage.tsx`](memory/MemoryPage.tsx.md)                   | ? |
| [`MemoryViewer.tsx`](memory/MemoryViewer.tsx.md)               | ? |
| [`MemoryViewerContext.tsx`](memory/MemoryViewerContext.tsx.md) | ? |
| [`MemoryWindow.tsx`](memory/MemoryWindow.tsx.md)               | ? |
| [`Overview.tsx`](memory/Overview.tsx.md)                       | ? |
| [`memoryUtils.ts`](memory/memoryUtils.ts.md)                   | ? |
| [`useMemoryLibrary.ts`](memory/useMemoryLibrary.ts.md)         | Browsing the memory store and editing the open memory, with ordered writes and undoable retires. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryViewer`](memory/MemoryViewer.tsx.md#interface-MemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewer.tsx:12-15` |
| [`MemoryViewerProvider`](memory/MemoryViewerContext.tsx.md#interface-MemoryViewerProvider) | function | ×1 | ×2 | Owns whether the central memory window is open. | `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` |
| [`useMemoryViewer`](memory/MemoryViewerContext.tsx.md#interface-useMemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewerContext.tsx:14-16` |

**`MemoryViewer`** · `src/frontend/features/memory/MemoryViewer.tsx:12-15` · function · ×1 files · ×1 uses

```tsx
export function MemoryViewer()
```

**`MemoryViewerProvider`** · `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` · function · ×1 files · ×2 uses

```tsx
export function MemoryViewerProvider({ children }: { children: ReactNode })
```

Owns whether the central memory window is open.

**`useMemoryViewer`** · `src/frontend/features/memory/MemoryViewerContext.tsx:14-16` · function · ×1 files · ×1 uses

```tsx
export function useMemoryViewer(): MemoryViewerContextState
```
