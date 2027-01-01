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
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentFrame.tsx`](DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PaneLayout`](#interface-PaneLayout) | type | ×2 | ×2 | The rendered page in its area. `height` is the area's, for the resize handles. | `src/frontend/features/workbench/WorkbenchSplit.tsx:12-14` |
| [`PageResizeHandles`](#interface-PageResizeHandles) | function | ×1 | ×1 | Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default. | `src/frontend/features/workbench/WorkbenchSplit.tsx:39-66` |
| [`usePaneLayout`](#interface-usePaneLayout) | function | ×1 | ×1 | The page layout in the area of `areaRef`. `resize` sets the page's width. | `src/frontend/features/workbench/WorkbenchSplit.tsx:27-36` |
| [`PageResize`](#interface-PageResize) | interface | ×0 | ×0 |  | `src/frontend/features/workbench/WorkbenchSplit.tsx:20-24` |

<a id="interface-PaneLayout"></a>

**`PaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:12-14` · type · ×2 files · ×2 uses

```tsx
export type PaneLayout
```

The rendered page in its area. `height` is the area's, for the resize handles.

<a id="interface-PageResizeHandles"></a>

**`PageResizeHandles`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:39-66` · function · ×1 files · ×1 uses

```tsx
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize })
```

Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default.

<a id="interface-usePaneLayout"></a>

**`usePaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:27-36` · function · ×1 files · ×1 uses

```tsx
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>): { layout: PaneLayout; resize: PageResize }
```

The page layout in the area of `areaRef`. `resize` sets the page's width.

<a id="interface-PageResize"></a>

**`PageResize`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:20-24` · interface · ×0 files · ×0 uses

```tsx
export interface PageResize
```
