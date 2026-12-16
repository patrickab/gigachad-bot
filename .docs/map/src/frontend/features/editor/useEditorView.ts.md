# `src/frontend/features/editor/useEditorView.ts`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorViewSwitch.tsx`](EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ARTIFACT_FILL`](#interface-ARTIFACT_FILL) | constant | ×2 | ×2 | Classes that let a tool artifact's figure take its container: `cqh` is the container's height, which the map and… | `src/frontend/features/editor/useEditorView.ts:42` |
| [`followFileLink`](#interface-followFileLink) | function | ×2 | ×2 | A click on a rendered `#file:&lt;path>` link hands `&lt;path>` to `onNavigate` instead of changing the URL hash. | `src/frontend/features/editor/useEditorView.ts:45-50` |
| [`plotFigureOf`](#interface-plotFigureOf) | function | ×2 | ×2 | The figure a `.json` document holds, null when it holds none. | `src/frontend/features/editor/useEditorView.ts:16-28` |
| [`EditorView`](#interface-EditorView) | type | ×1 | ×4 |  | `src/frontend/features/editor/useEditorView.ts:8` |
| [`isMarkdownArtifact`](#interface-isMarkdownArtifact) | function | ×1 | ×1 | A Markdown document the diagram or mind map tool wrote: a markmap fence, or the diagram tool's header plus a mermaid… | `src/frontend/features/editor/useEditorView.ts:32-34` |
| [`isToolArtifact`](#interface-isToolArtifact) | function | ×1 | ×1 | Plots, mind maps and diagrams open rendered, their text is the secondary view. | `src/frontend/features/editor/useEditorView.ts:37-39` |
| [`useEditorView`](#interface-useEditorView) | function | ×1 | ×1 | Edit or preview mode, defaulted once per document when its content first loads: preview for tool artifacts. | `src/frontend/features/editor/useEditorView.ts:53-60` |

<a id="interface-ARTIFACT_FILL"></a>

**`ARTIFACT_FILL`** · `src/frontend/features/editor/useEditorView.ts:42` · constant · ×2 files · ×2 uses

```ts
export const ARTIFACT_FILL
```

Classes that let a tool artifact's figure take its container: `cqh` is the container's height, which the map and diagram read as their own, instead of the inline chat size.

<a id="interface-followFileLink"></a>

**`followFileLink`** · `src/frontend/features/editor/useEditorView.ts:45-50` · function · ×2 files · ×2 uses

```ts
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void
```

A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash.

<a id="interface-plotFigureOf"></a>

**`plotFigureOf`** · `src/frontend/features/editor/useEditorView.ts:16-28` · function · ×2 files · ×2 uses

```ts
export function plotFigureOf(path: string, content: string): PlotFigure | null
```

The figure a `.json` document holds, null when it holds none.

- `.plot.json` (the plot tool's documents): any JSON object, Plotly validates the interior
- Any other `.json`: only what `fig.to_json()` writes, a `data` array of traces beside a `layout` object

<a id="interface-EditorView"></a>

**`EditorView`** · `src/frontend/features/editor/useEditorView.ts:8` · type · ×1 files · ×4 uses

```ts
export type EditorView
```

<a id="interface-isMarkdownArtifact"></a>

**`isMarkdownArtifact`** · `src/frontend/features/editor/useEditorView.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function isMarkdownArtifact(content: string): boolean
```

A Markdown document the diagram or mind map tool wrote: a markmap fence, or the diagram tool's header plus a mermaid fence.
 A note that merely contains a mermaid block is ordinary Markdown: it opens in edit and previews inline.

<a id="interface-isToolArtifact"></a>

**`isToolArtifact`** · `src/frontend/features/editor/useEditorView.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function isToolArtifact(path: string, content: string): boolean
```

Plots, mind maps and diagrams open rendered, their text is the secondary view.

<a id="interface-useEditorView"></a>

**`useEditorView`** · `src/frontend/features/editor/useEditorView.ts:53-60` · function · ×1 files · ×1 uses

```ts
export function useEditorView(path: string, content: string | null, loadedPath: string | null)
```

Edit or preview mode, defaulted once per document when its content first loads: preview for tool artifacts.
