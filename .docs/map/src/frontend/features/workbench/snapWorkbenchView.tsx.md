# `src/frontend/features/workbench/snapWorkbenchView.tsx`

Lets the workbench's document float or snap aside while its chat fills the tab.

Consumes:
- The shared view system and the tab's id, so each tab owns its own floating document

Provides:
- The `workbench` view kind, which as a tab item is the document's file
- The view id of the current tab's document and whether it has left the tab

Facts:
- It counts as out of the tab also while the view is put away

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
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorkbenchSnap`](#interface-useWorkbenchSnap) | function | ×3 | ×3 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:29-33` |
| [`workbenchView`](#interface-workbenchView) | constant | ×3 | ×3 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:12-21` |
| [`WorkbenchSnap`](#interface-WorkbenchSnap) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:23-27` |

<a id="interface-useWorkbenchSnap"></a>

**`useWorkbenchSnap`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:29-33` · function · ×3 files · ×3 uses

```tsx
export function useWorkbenchSnap(): WorkbenchSnap
```

<a id="interface-workbenchView"></a>

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:12-21` · constant · ×3 files · ×3 uses

```tsx
export const workbenchView
```

<a id="interface-WorkbenchSnap"></a>

**`WorkbenchSnap`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:23-27` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchSnap
```
