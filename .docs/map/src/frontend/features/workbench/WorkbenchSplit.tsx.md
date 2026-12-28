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
| [`PaneLayout`](#interface-PaneLayout) | type | ×2 | ×3 | Shared by the editor's and the rendered page: same width and top edge, `height` is the editor's. | `src/frontend/features/workbench/WorkbenchSplit.tsx:18-22` |
| [`useWorkbenchView`](#interface-useWorkbenchView) | function | ×2 | ×2 | The view, remembered on this device, and `show(side)` to bring a hidden side back. A framed document has its own view,… | `src/frontend/features/workbench/WorkbenchSplit.tsx:27-37` |
| [`FramedViewSwitch`](#interface-FramedViewSwitch) | function | ×1 | ×1 | The view switch in a framed document's bar, without split. | `src/frontend/features/workbench/WorkbenchSplit.tsx:108-112` |
| [`PageResizeHandles`](#interface-PageResizeHandles) | function | ×1 | ×1 | Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default. | `src/frontend/features/workbench/WorkbenchSplit.tsx:68-95` |
| [`WorkbenchView`](#interface-WorkbenchView) | type | ×1 | ×2 |  | `src/frontend/features/workbench/WorkbenchSplit.tsx:15` |
| [`WorkbenchViewSwitch`](#interface-WorkbenchViewSwitch) | function | ×1 | ×1 |  | `src/frontend/features/workbench/WorkbenchSplit.tsx:103-105` |
| [`usePaneLayout`](#interface-usePaneLayout) | function | ×1 | ×1 | The page layout in the split area of `areaRef`. `resize` sets a single view's page width, null in split view or a frame. | `src/frontend/features/workbench/WorkbenchSplit.tsx:52-65` |
| [`PageResize`](#interface-PageResize) | interface | ×0 | ×0 |  | `src/frontend/features/workbench/WorkbenchSplit.tsx:45-49` |
| [`WorkbenchSide`](#interface-WorkbenchSide) | type | ×0 | ×0 |  | `src/frontend/features/workbench/WorkbenchSplit.tsx:24` |

<a id="interface-PaneLayout"></a>

**`PaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:18-22` · type · ×2 files · ×3 uses

```tsx
export type PaneLayout
```

Shared by the editor's and the rendered page: same width and top edge, `height` is the editor's.

<a id="interface-useWorkbenchView"></a>

**`useWorkbenchView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:27-37` · function · ×2 files · ×2 uses

```tsx
export function useWorkbenchView(isFramed = false): [WorkbenchView, (view: WorkbenchView) => void, (side: WorkbenchSide) => void]
```

The view, remembered on this device, and `show(side)` to bring a hidden side back. A framed document has its own view, without split.

<a id="interface-FramedViewSwitch"></a>

**`FramedViewSwitch`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:108-112` · function · ×1 files · ×1 uses

```tsx
export function FramedViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void })
```

The view switch in a framed document's bar, without split.

<a id="interface-PageResizeHandles"></a>

**`PageResizeHandles`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:68-95` · function · ×1 files · ×1 uses

```tsx
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize })
```

Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default.

<a id="interface-WorkbenchView"></a>

**`WorkbenchView`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:15` · type · ×1 files · ×2 uses

```tsx
export type WorkbenchView
```

<a id="interface-WorkbenchViewSwitch"></a>

**`WorkbenchViewSwitch`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:103-105` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void })
```

<a id="interface-usePaneLayout"></a>

**`usePaneLayout`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:52-65` · function · ×1 files · ×1 uses

```tsx
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, view: WorkbenchView, isFramed = false): { layout: PaneLayout; resize: PageResize | null }
```

The page layout in the split area of `areaRef`. `resize` sets a single view's page width, null in split view or a frame.

<a id="interface-PageResize"></a>

**`PageResize`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:45-49` · interface · ×0 files · ×0 uses

```tsx
export interface PageResize
```

<a id="interface-WorkbenchSide"></a>

**`WorkbenchSide`** · `src/frontend/features/workbench/WorkbenchSplit.tsx:24` · type · ×0 files · ×0 uses

```tsx
export type WorkbenchSide
```
