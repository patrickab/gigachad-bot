# `src/frontend/app/_components/FloatViewButton.tsx`

?

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../../features/editor/openDocuments.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FloatViewButton`](#interface-FloatViewButton) | function | ×1 | ×4 | Take what the tab shows, as the view `kind`, out of it into a floating window, by a click or by dragging the button out. | `src/frontend/app/_components/FloatViewButton.tsx:22-56` |
| [`FloatWorkbenchButton`](#interface-FloatWorkbenchButton) | function | ×1 | ×1 | Take the document of the tab's workbench out into a window, by a click or by dragging the button out; its chat then… | `src/frontend/app/_components/FloatViewButton.tsx:59-64` |

<a id="interface-FloatViewButton"></a>

**`FloatViewButton`** · `src/frontend/app/_components/FloatViewButton.tsx:22-56` · function · ×1 files · ×4 uses

```tsx
export function FloatViewButton({ kind, path, title, className }: { kind: SnapViewKind; path: string; title?: string; className?: string })
```

Take what the tab shows, as the view `kind`, out of it into a floating window, by a click or by dragging the button out.

- A tab opened for it closes, which shows the tab it was opened over again; views docked in it float too
- Any other tab shows its chat again
- Unsaved text is stored first, as the window reads the stored one; when that fails, or the tab shows something else by then, nothing moves

<a id="interface-FloatWorkbenchButton"></a>

**`FloatWorkbenchButton`** · `src/frontend/app/_components/FloatViewButton.tsx:59-64` · function · ×1 files · ×1 uses

```tsx
export function FloatWorkbenchButton({ path, projectSlug }: { path: string; projectSlug: string | null })
```

Take the document of the tab's workbench out into a window, by a click or by dragging the button out; its chat then fills the tab.
