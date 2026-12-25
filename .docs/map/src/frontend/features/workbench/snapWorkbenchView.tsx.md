# `src/frontend/features/workbench/snapWorkbenchView.tsx`

The workbench's document as a view that floats and snaps (`components/ui/snap-view`), while its chat fills the tab.

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../editor/snapViews.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workbenchView`](#interface-workbenchView) | constant | ×2 | ×2 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:14-23` |
| [`WorkbenchSnap`](#interface-WorkbenchSnap) | interface | ×1 | ×1 | Where a workbench's document shows: `isFramed` once it left the tab, also while it is put away. | `src/frontend/features/workbench/snapWorkbenchView.tsx:26-29` |
| [`useWorkbenchSnap`](#interface-useWorkbenchSnap) | function | ×1 | ×1 | Where the document of the enclosing tab's workbench shows. | `src/frontend/features/workbench/snapWorkbenchView.tsx:32-36` |

<a id="interface-workbenchView"></a>

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:14-23` · constant · ×2 files · ×2 uses

```tsx
export const workbenchView
```

<a id="interface-WorkbenchSnap"></a>

**`WorkbenchSnap`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:26-29` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchSnap
```

Where a workbench's document shows: `isFramed` once it left the tab, also while it is put away.

<a id="interface-useWorkbenchSnap"></a>

**`useWorkbenchSnap`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:32-36` · function · ×1 files · ×1 uses

```tsx
export function useWorkbenchSnap(): WorkbenchSnap
```

Where the document of the enclosing tab's workbench shows.
