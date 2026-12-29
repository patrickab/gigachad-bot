# `src/frontend/components/content/visualFiles.ts`

Tells saved plots and diagrams from other documents by their file name ending.

Provides:
- The `.plot.json` and `.diagram.md` endings, checks for both and the title without the ending

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](PlotElement.tsx.md)
- [`src/frontend/components/content/VisualActions.tsx`](VisualActions.tsx.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../diagram/PictureFrame.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../../features/editor/InsertVisual.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../../features/workbench/InsertIntoDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`visualTitle`](#interface-visualTitle) | constant | ×3 | ×3 | The file name without the ending of a visual. | `src/frontend/components/content/visualFiles.ts:10` |
| [`DIAGRAM_EXTENSION`](#interface-DIAGRAM_EXTENSION) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:4` |
| [`PLOT_EXTENSION`](#interface-PLOT_EXTENSION) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:3` |
| [`isDiagramPath`](#interface-isDiagramPath) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:7` |
| [`isPlotPath`](#interface-isPlotPath) | constant | ×2 | ×4 |  | `src/frontend/components/content/visualFiles.ts:6` |

<a id="interface-visualTitle"></a>

**`visualTitle`** · `src/frontend/components/content/visualFiles.ts:10` · constant · ×3 files · ×3 uses

```ts
export const visualTitle
```

The file name without the ending of a visual.

<a id="interface-DIAGRAM_EXTENSION"></a>

**`DIAGRAM_EXTENSION`** · `src/frontend/components/content/visualFiles.ts:4` · constant · ×2 files · ×2 uses

```ts
export const DIAGRAM_EXTENSION
```

<a id="interface-PLOT_EXTENSION"></a>

**`PLOT_EXTENSION`** · `src/frontend/components/content/visualFiles.ts:3` · constant · ×2 files · ×2 uses

```ts
export const PLOT_EXTENSION
```

<a id="interface-isDiagramPath"></a>

**`isDiagramPath`** · `src/frontend/components/content/visualFiles.ts:7` · constant · ×2 files · ×2 uses

```ts
export const isDiagramPath
```

<a id="interface-isPlotPath"></a>

**`isPlotPath`** · `src/frontend/components/content/visualFiles.ts:6` · constant · ×2 files · ×4 uses

```ts
export const isPlotPath
```
