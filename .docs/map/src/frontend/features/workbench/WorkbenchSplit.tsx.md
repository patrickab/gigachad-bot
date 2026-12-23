# `src/frontend/features/workbench/WorkbenchSplit.tsx`

The workbench's editor/render split: view choice, pane layout, page-edge resize handles and the view switch.

PageResizeHandles resizes a single-pane page symmetrically by a captured pointer drag (lib/pointer capturePointerDrag) without a page cursor or selection lock; a double click resets the width.

Consumes:
- lib/pointer capturePointerDrag
- useDeviceSetting workbenchView and workbenchPageWidth
- useElementSize
- PillTabs

Provides:
- useWorkbenchView, usePaneLayout, PageResizeHandles, WorkbenchViewSwitch, PaneLayout, PageResize types

Facts:
- The page drag has no unmount cleanup; its listeners sit on the handle element and go with it

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PaneLayout`](#interface-PaneLayout) | type | ×2 | ×3 | Where the editor and the rendered file sit in their panes: same width, same top edge, `height` is the editor's. | `src/frontend/features/workbench/WorkbenchSplit.tsx:19` |
| [`useWorkbenchView`](#interface-useWorkbenchView) | function | ×2 | ×2 | The view, remembered on this device for every workbench tab, and `show(side)`, which brings `side` back when the view… | `src/frontend/features/workbench/WorkbenchSplit.tsx:25-33` |
| [`PageResizeHandles`](#interface-PageResizeHandles) | function | ×1 | ×1 | Strips on both edges of a single-pane page, styled like the sidebars' resize edge,: dragging either resizes the… | `src/frontend/features/workbench/WorkbenchSplit.tsx:74-102` |
| [`WorkbenchView`](#interface-WorkbenchView) | type | ×1 | ×2 | What the editor and rendered file split shows: one pane or both side by side. | `src/frontend/features/workbench/WorkbenchSplit.tsx:16` |
| [`WorkbenchViewSwitch`](#interface-WorkbenchViewSwitch) | function | ×1 | ×1 | Top-bar switch between editor only, both side by side, and the rendered file only. | `src/frontend/features/workbench/WorkbenchSplit.tsx:111-113` |
| [`usePaneLayout`](#interface-usePaneLayout) | function | ×1 | ×1 | Where Neovim and the rendered file sit in a pane of the split in `areaRef`: same width, same top edge. | `src/frontend/features/workbench/WorkbenchSplit.tsx:59-71` |
| [`PageResize`](#interface-PageResize) | interface | ×0 | ×0 | What the page-edge handles of a single-pane view do. | `src/frontend/features/workbench/WorkbenchSplit.tsx:44-50` |
| [`WorkbenchSide`](#interface-WorkbenchSide) | type | ×0 | ×0 | One of the split's two panes: Neovim's page or the rendered file. | `src/frontend/features/workbench/WorkbenchSplit.tsx:22` |

<a id="interface-PaneLayout"></a>

**`PaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:19` · type · ×2 files · ×3 uses

```tsx
export type PaneLayout
```

Where the editor and the rendered file sit in their panes: same width, same top edge, `height` is the editor's.

<a id="interface-useWorkbenchView"></a>

**`useWorkbenchView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:25-33` · function · ×2 files · ×2 uses

```tsx
export function useWorkbenchView(): [WorkbenchView, (view: WorkbenchView) => void, (side: WorkbenchSide) => void]
```

The view, remembered on this device for every workbench tab, and `show(side)`, which brings `side` back when the view hides it.

<a id="interface-PageResizeHandles"></a>

**`PageResizeHandles`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:74-102` · function · ×1 files · ×1 uses

```tsx
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize })
```

Strips on both edges of a single-pane page, styled like the sidebars' resize edge,: dragging either resizes the centered page symmetrically, a double click restores the default. Fills its positioned parent.

<a id="interface-WorkbenchView"></a>

**`WorkbenchView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:16` · type · ×1 files · ×2 uses

```tsx
export type WorkbenchView
```

What the editor and rendered file split shows: one pane or both side by side.

<a id="interface-WorkbenchViewSwitch"></a>

**`WorkbenchViewSwitch`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:111-113` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void })
```

Top-bar switch between editor only, both side by side, and the rendered file only.

<a id="interface-usePaneLayout"></a>

**`usePaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:59-71` · function · ×1 files · ×1 uses

```tsx
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, view: WorkbenchView): { layout: PaneLayout; resize: PageResize | null }
```

Where Neovim and the rendered file sit in a pane of the split in `areaRef`: same width, same top edge.

- Split view: each page fills its half up to the PDF viewer's `RENDER_WIDTH` cap, centered, so opening a side panel only changes the width
- Single view: the page may be dragged wider or narrower (`resize`, remembered on this device for both single views); without a chosen width it is the split's default
- `height` ends `PANE_BOTTOM_PX` above the bottom, the rendered pane scrolls inside it

<a id="interface-PageResize"></a>

**`PageResize`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:44-50` · interface · ×0 files · ×0 uses

```tsx
export interface PageResize
```

What the page-edge handles of a single-pane view do.

<a id="interface-WorkbenchSide"></a>

**`WorkbenchSide`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:22` · type · ×0 files · ×0 uses

```tsx
export type WorkbenchSide
```

One of the split's two panes: Neovim's page or the rendered file.
