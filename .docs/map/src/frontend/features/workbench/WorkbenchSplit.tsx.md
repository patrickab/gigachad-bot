# `src/frontend/features/workbench/WorkbenchSplit.tsx`

Decides how a workbench splits editor and rendered file: the view switch, page sizes and drag-to-resize edges.

Consumes:
- Two settings kept per device: the chosen view and the page width
- The PDF viewer's page width, which caps the default width

Provides:
- One layout for both panes, with the same width and top edge
- Bringing a hidden pane back by switching to the split view

State:
- View and page width are device settings, shared by every workbench tab

Facts:
- A page drag stores the width on every pointer move, which re-renders every mounted workbench
- Only a single-pane view can be resized; the split always uses the default width
- Bringing a pane back reads the stored view at that moment, so a late answer does not act on an outdated view
- Dragging changes the width by twice the pointer's movement, because the page stays centred

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](../../components/ui/snap-view/SnapBar.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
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
| [`PaneLayout`](#interface-PaneLayout) | type | ×2 | ×3 | Where the editor and the rendered file sit in their panes: same width, same top edge, `height` is the editor's. | `src/frontend/features/workbench/WorkbenchSplit.tsx:21-25` |
| [`useWorkbenchView`](#interface-useWorkbenchView) | function | ×2 | ×2 | The view, remembered on this device for every workbench tab, and `show(side)`, which brings `side` back when the view… | `src/frontend/features/workbench/WorkbenchSplit.tsx:31-41` |
| [`FramedViewSwitch`](#interface-FramedViewSwitch) | function | ×1 | ×1 | The switch of a framed document's bar: Neovim or the rendered file. | `src/frontend/features/workbench/WorkbenchSplit.tsx:125-129` |
| [`PageResizeHandles`](#interface-PageResizeHandles) | function | ×1 | ×1 | Strips on both edges of a single-pane page, styled like the sidebars' resize edge,: dragging either resizes the… | `src/frontend/features/workbench/WorkbenchSplit.tsx:83-111` |
| [`WorkbenchView`](#interface-WorkbenchView) | type | ×1 | ×2 | What the editor and rendered file split shows: one pane or both side by side. | `src/frontend/features/workbench/WorkbenchSplit.tsx:18` |
| [`WorkbenchViewSwitch`](#interface-WorkbenchViewSwitch) | function | ×1 | ×1 | Top-bar switch between editor only, both side by side, and the rendered file only. | `src/frontend/features/workbench/WorkbenchSplit.tsx:120-122` |
| [`usePaneLayout`](#interface-usePaneLayout) | function | ×1 | ×1 | Where Neovim and the rendered file sit in a pane of the split in `areaRef`: same width, same top edge. | `src/frontend/features/workbench/WorkbenchSplit.tsx:67-80` |
| [`PageResize`](#interface-PageResize) | interface | ×0 | ×0 | What the page-edge handles of a single-pane view do. | `src/frontend/features/workbench/WorkbenchSplit.tsx:51-57` |
| [`WorkbenchSide`](#interface-WorkbenchSide) | type | ×0 | ×0 | One of the split's two panes: Neovim's page or the rendered file. | `src/frontend/features/workbench/WorkbenchSplit.tsx:28` |

<a id="interface-PaneLayout"></a>

**`PaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:21-25` · type · ×2 files · ×3 uses

```tsx
export type PaneLayout
```

Where the editor and the rendered file sit in their panes: same width, same top edge, `height` is the editor's.

<a id="interface-useWorkbenchView"></a>

**`useWorkbenchView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:31-41` · function · ×2 files · ×2 uses

```tsx
export function useWorkbenchView(isFramed = false): [WorkbenchView, (view: WorkbenchView) => void, (side: WorkbenchSide) => void]
```

The view, remembered on this device for every workbench tab, and `show(side)`, which brings `side` back when the view hides it. A framed document has a view of its own, without the split.

<a id="interface-FramedViewSwitch"></a>

**`FramedViewSwitch`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:125-129` · function · ×1 files · ×1 uses

```tsx
export function FramedViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void })
```

The switch of a framed document's bar: Neovim or the rendered file.

<a id="interface-PageResizeHandles"></a>

**`PageResizeHandles`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:83-111` · function · ×1 files · ×1 uses

```tsx
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize })
```

Strips on both edges of a single-pane page, styled like the sidebars' resize edge,: dragging either resizes the centered page symmetrically, a double click restores the default. Fills its positioned parent.

<a id="interface-WorkbenchView"></a>

**`WorkbenchView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:18` · type · ×1 files · ×2 uses

```tsx
export type WorkbenchView
```

What the editor and rendered file split shows: one pane or both side by side.

<a id="interface-WorkbenchViewSwitch"></a>

**`WorkbenchViewSwitch`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:120-122` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void })
```

Top-bar switch between editor only, both side by side, and the rendered file only.

<a id="interface-usePaneLayout"></a>

**`usePaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:67-80` · function · ×1 files · ×1 uses

```tsx
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, view: WorkbenchView, isFramed = false): { layout: PaneLayout; resize: PageResize | null }
```

Where Neovim and the rendered file sit in a pane of the split in `areaRef`: same width, same top edge.

- Split view: each page fills its half up to the PDF viewer's `RENDER_WIDTH` cap, centered, so opening a side panel only changes the width
- Single view: the page may be dragged wider or narrower (`resize`, remembered on this device for both single views); without a chosen width it is the split's default
- `height` ends `PANE_BOTTOM_PX` above the bottom, the rendered pane scrolls inside it
- `isFramed`: the pane fills its frame without margins

<a id="interface-PageResize"></a>

**`PageResize`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:51-57` · interface · ×0 files · ×0 uses

```tsx
export interface PageResize
```

What the page-edge handles of a single-pane view do.

<a id="interface-WorkbenchSide"></a>

**`WorkbenchSide`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:28` · type · ×0 files · ×0 uses

```tsx
export type WorkbenchSide
```

One of the split's two panes: Neovim's page or the rendered file.
