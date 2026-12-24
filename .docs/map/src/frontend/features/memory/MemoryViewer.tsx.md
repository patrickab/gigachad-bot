# `src/frontend/features/memory/MemoryViewer.tsx`

Mounts the Memory window when it is open and loads its code only then.

Consumes:
- The shared open state of the Memory window

Provides:
- Keeps the memory browser out of the start page's bundle

Facts:
- Closing unmounts the window, so it always reopens at the topic list with a fresh read

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/features/memory/MemoryViewerContext.tsx`](MemoryViewerContext.tsx.md)
- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryViewer`](#interface-MemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewer.tsx:12-15` |

<a id="interface-MemoryViewer"></a>

**`MemoryViewer`** · `src/frontend/features/memory/MemoryViewer.tsx:12-15` · function · ×1 files · ×1 uses

```tsx
export function MemoryViewer()
```
