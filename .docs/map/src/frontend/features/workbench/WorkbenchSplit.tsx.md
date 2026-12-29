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
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](../../components/ui/snap-view/SnapBar.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](arrangement.ts.md)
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
| [`PaneLayout`](#interface-PaneLayout) | type | ×2 | ×6 | Shared by the editor's and the rendered page: same width and top edge, `height` is the editor's. | `src/frontend/features/workbench/WorkbenchSplit.tsx:15-19` |
| [`useFramedView`](#interface-useFramedView) | function | ×2 | ×2 | Remembered on this device. | `src/frontend/features/workbench/WorkbenchSplit.tsx:25-27` |
| [`FramedView`](#interface-FramedView) | type | ×1 | ×2 | The half a document shows in a window or panel. | `src/frontend/features/workbench/WorkbenchSplit.tsx:22` |
| [`FramedViewSwitch`](#interface-FramedViewSwitch) | function | ×1 | ×1 | The view switch in a framed document's bar. | `src/frontend/features/workbench/WorkbenchSplit.tsx:88-92` |
| [`PageResizeHandles`](#interface-PageResizeHandles) | function | ×1 | ×1 | Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default. | `src/frontend/features/workbench/WorkbenchSplit.tsx:53-80` |
| [`usePaneLayout`](#interface-usePaneLayout) | function | ×1 | ×1 | The page layout in the area of `areaRef`. `resize` sets the page's width, null in a frame. | `src/frontend/features/workbench/WorkbenchSplit.tsx:40-50` |
| [`PageResize`](#interface-PageResize) | interface | ×0 | ×0 |  | `src/frontend/features/workbench/WorkbenchSplit.tsx:33-37` |

<a id="interface-PaneLayout"></a>

**`PaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:15-19` · type · ×2 files · ×6 uses

```tsx
export type PaneLayout
```

Shared by the editor's and the rendered page: same width and top edge, `height` is the editor's.

<a id="interface-useFramedView"></a>

**`useFramedView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:25-27` · function · ×2 files · ×2 uses

```tsx
export function useFramedView()
```

Remembered on this device.

<a id="interface-FramedView"></a>

**`FramedView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:22` · type · ×1 files · ×2 uses

```tsx
export type FramedView
```

The half a document shows in a window or panel.

<a id="interface-FramedViewSwitch"></a>

**`FramedViewSwitch`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:88-92` · function · ×1 files · ×1 uses

```tsx
export function FramedViewSwitch({ view, onChange }: { view: FramedView; onChange: (view: FramedView) => void })
```

The view switch in a framed document's bar.

<a id="interface-PageResizeHandles"></a>

**`PageResizeHandles`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:53-80` · function · ×1 files · ×1 uses

```tsx
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize })
```

Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default.

<a id="interface-usePaneLayout"></a>

**`usePaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:40-50` · function · ×1 files · ×1 uses

```tsx
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, isFramed = false): { layout: PaneLayout; resize: PageResize | null }
```

The page layout in the area of `areaRef`. `resize` sets the page's width, null in a frame.

<a id="interface-PageResize"></a>

**`PageResize`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:33-37` · interface · ×0 files · ×0 uses

```tsx
export interface PageResize
```
