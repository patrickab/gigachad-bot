# `src/frontend/components/content/PlotElement.tsx`

Shows a Plotly chart from an agent, notebook or saved figure, with zoom, fullscreen, copy, save and download.

An agent's tool, a notebook output or a saved figure file supplies a Plotly figure; this component decides its size, theme and gestures so charts fit the app wherever they appear. The charting library loads only when a chart is shown, and the formula typesetter MathJax only for a chart with formulas.

Consumes:
- A figure of data, layout and optional frames
- The app's theme name, custom palette key and CSS colors, applied through the plot theme helpers
- The shared copy and save buttons for visuals

Provides:
- A chart that follows its host's width, or also its height in fill mode and in fullscreen
- PNG download and image copy on the page's background color, although the live chart is transparent
- A failed PNG download shown for a moment on the button and told to screen readers
- Formulas written as `$…$` in any text of a figure are typeset on the first draw

Invariants:
- MathJax must have finished starting up before a chart whose text holds `$…$` is drawn
- `window.MathJax` must be set with `typeset: false` before the import, otherwise it typesets the whole page
- The config object and the empty trace list must stay module-level: a new identity redraws the chart
- The chart is not mounted until the host has a width above zero
- react-plotly redraws when `data`, `layout` or `config` changes identity, so all three stay the same objects while figure, theme and size do

State:
- The measured host size and the fullscreen flag live in React state

Facts:
- The options of `next/dynamic` must be an object literal at the call
- Fill mode needs a parent with a definite height
- Trackpad pinches (trusted ctrl+wheel) are swallowed; touch pinches are replayed as synthetic wheel events, which that handler lets pass
- The host carries the own-wheel attribute of `lib/wheelGestures.ts`, so the desktop app does not zoom itself on Ctrl+wheel or a pinch over the chart
- A click on download before the chart is drawn does nothing
- The export changes the live chart's background and restores it even when the export fails

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](VisualActions.tsx.md)
- [`src/frontend/components/content/plotTheme.ts`](plotTheme.ts.md)
- [`src/frontend/components/content/visualFiles.ts`](visualFiles.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../ui/ErrorText.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/usePaletteKey.ts`](../../hooks/usePaletteKey.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/download.ts`](../../lib/download.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/wheelGestures.ts`](../../lib/wheelGestures.ts.md)
- [`src/frontend/packages/chat-ui/src/useActionFeedback.ts`](../../packages/chat-ui/src/useActionFeedback.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](../../features/notebook/outputRenderers.tsx.md)
- [`src/frontend/features/threads/ThreadPlot.tsx`](../../features/threads/ThreadPlot.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotElement`](#interface-PlotElement) | constant | ×8 | ×10 | Memoized: a canvas renders its plots anew on every frame of a pan or zoom | `src/frontend/components/content/PlotElement.tsx:107-260` |
| [`hasFormula`](#interface-hasFormula) | function | ×0 | ×0 | Whether any text in a figure, or in a part of one, holds a `$…$` formula. | `src/frontend/components/content/PlotElement.tsx:58-62` |

<a id="interface-PlotElement"></a>

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:107-260` · constant · ×8 files · ×10 uses

```tsx
export const PlotElement
```

Memoized: a canvas renders its plots anew on every frame of a pan or zoom

<a id="interface-hasFormula"></a>

**`hasFormula`** · `src/frontend/components/content/PlotElement.tsx:58-62` · function · ×0 files · ×0 uses

```tsx
export function hasFormula(figurePart: unknown): boolean
```

Whether any text in a figure, or in a part of one, holds a `$…$` formula.
