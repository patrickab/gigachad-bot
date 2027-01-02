# `src/frontend/app/_components/FloatViewButton.tsx`

Button that moves what a tab shows into a floating window, by clicking or dragging it out.

Consumes:
- The floating view system, to open the view of the given kind and to float the tab's docked views
- The tab context and tab strip
- The open editors' save-then-leave rule for the shown path

Provides:
- One float button for any view kind

Invariants:
- Unsaved text is stored first: nothing moves when a save is refused, or the tab shows something else by then

Facts:
- A tab that was opened for the content closes and its docked views float too; any other tab goes back to its chat
- The floating view is opened after the docked ones so that it lies on top
- A second click or drag while a save still runs is ignored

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
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FloatViewButton`](#interface-FloatViewButton) | function | ×1 | ×4 | Move what the tab shows into a floating window, by a click or by dragging the button out. | `src/frontend/app/_components/FloatViewButton.tsx:20-48` |

<a id="interface-FloatViewButton"></a>

**`FloatViewButton`** · `src/frontend/app/_components/FloatViewButton.tsx:20-48` · function · ×1 files · ×4 uses

```tsx
export function FloatViewButton({ kind, path, title, repo, className }: { kind: SnapViewKind; path: string; title?: string; repo?: string | null; className?: string })
```

Move what the tab shows into a floating window, by a click or by dragging the button out.
- A tab opened for it closes and its docked views float too, any other tab shows its chat again
- Unsaved text is stored first: nothing moves when that fails, or the tab shows something else by then
