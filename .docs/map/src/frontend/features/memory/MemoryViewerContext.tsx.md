# `src/frontend/features/memory/MemoryViewerContext.tsx`

Shares whether the Memory window is open, so any part of the app can open or close it.

Provides:
- Opening and closing the one Memory window from anywhere below the provider

Invariants:
- Reading it outside its provider throws

State:
- The open flag, in the provider's component state; not persisted

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/memory/MemoryViewer.tsx`](MemoryViewer.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useMemoryViewer`](#interface-useMemoryViewer) | function | ×2 | ×2 |  | `src/frontend/features/memory/MemoryViewerContext.tsx:14-16` |
| [`MemoryViewerProvider`](#interface-MemoryViewerProvider) | function | ×1 | ×2 | Owns whether the central memory window is open. | `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` |

<a id="interface-useMemoryViewer"></a>

**`useMemoryViewer`** · `src/frontend/features/memory/MemoryViewerContext.tsx:14-16` · function · ×2 files · ×2 uses

```tsx
export function useMemoryViewer(): MemoryViewerContextState
```

<a id="interface-MemoryViewerProvider"></a>

**`MemoryViewerProvider`** · `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` · function · ×1 files · ×2 uses

```tsx
export function MemoryViewerProvider({ children }: { children: ReactNode })
```

Owns whether the central memory window is open.
