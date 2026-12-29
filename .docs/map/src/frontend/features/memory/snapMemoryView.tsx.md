# `src/frontend/features/memory/snapMemoryView.tsx`

Registers the user's memory as a left sidebar tool whose topics open beside the tab in front

Consumes:
- The snap view system (floating or docked views) and the lazily loaded memory views

Provides:
- The memory view the app shell adds as a sidebar tool; a chosen topic opens in a view of its own

Facts:
- The topic page is keyed by path so that nothing carries over between topics
- Each view tells its memory page whether it is shown

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](MemoryLibrary.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](memoryUtils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`userMemoryView`](#interface-userMemoryView) | constant | ×0 | ×0 |  | `src/frontend/features/memory/snapMemoryView.tsx:31-39` |

<a id="interface-userMemoryView"></a>

**`userMemoryView`** · `src/frontend/features/memory/snapMemoryView.tsx:31-39` · constant · ×0 files · ×0 uses

```tsx
export const userMemoryView
```
