# `src/frontend/components/content/PlotElement.tsx`

Shows an interactive Plotly chart from an agent, a notebook or a saved figure, with zoom, fullscreen and PNG download.

An agent's tool, a notebook output or a saved figure file supplies a Plotly figure; this component decides its size, theme and gestures so charts fit the app wherever they appear. The charting library loads only when a chart is actually shown, and the formula typesetter MathJax only for a chart with formulas.

Consumes:
- A figure of data, layout and optional frames, from the `sandbox_plot` tool, another sandbox run, a notebook output or a figure file
- The app's theme name and CSS colors, applied through the plot theme helpers

Provides:
- A chart that follows its host's width, or also its height in fill mode and in fullscreen
- PNG export on the page's background color, although the live chart is transparent
- Formulas written as `$…$` in any text of a figure are typeset on the first draw

Invariants:
- MathJax must have finished starting up before a chart whose text holds `$…$` is drawn: Plotly looks for the global each time it draws a text, not when it initializes
- `window.MathJax` must be set with `typeset: false` before the import: by default MathJax typesets the whole page on load, including nodes React and CodeMirror own
- The config object and the empty trace list must stay module-level: a new identity redraws the chart on every render of this component, which is memoized and so skips host renders with the same figure
- The chart is not mounted until the host has a width above zero

State:
- The measured host size and the fullscreen flag live in React state
- MathJax is a page-wide global that stays loaded after the first chart with a formula

Facts:
- The formula check follows Plotly's own rule, two dollars in one text, so a title such as `$5 to $10` counts as a formula
- The options of `next/dynamic` must be an object literal at the call; a shared constant breaks the build of the page
- Fill mode needs a parent with a definite height
- Trackpad pinches (trusted ctrl+wheel events) are swallowed, since Plotly would zoom too slowly and the browser would zoom the page
- Touch pinches are replayed as synthetic wheel events; the untrusted flag and missing ctrl key let them pass the swallowing handler
- Two-finger touches are hidden from Plotly, whose own drag would rotate or pan during a pinch
- The export temporarily changes the live chart's background and restores it even when the download fails

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](VisualActions.tsx.md)
- [`src/frontend/components/content/plotTheme.ts`](plotTheme.ts.md)
- [`src/frontend/components/content/visualFiles.ts`](visualFiles.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/usePaletteKey.ts`](../../hooks/usePaletteKey.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](../../features/notebook/outputRenderers.tsx.md)
- [`src/frontend/features/pi/ThreadPlot.tsx`](../../features/pi/ThreadPlot.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotElement`](#interface-PlotElement) | constant | ×9 | ×11 | Renders a figure the `sandbox_plot` tool produced. Theme values remain defaults the model can override; dimensions and… | `src/frontend/components/content/PlotElement.tsx:95-256` |
| [`hasFormula`](#interface-hasFormula) | function | ×0 | ×0 | Whether any text in a figure, or in a part of one, holds a `$…$` formula. | `src/frontend/components/content/PlotElement.tsx:54-58` |

<a id="interface-PlotElement"></a>

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:95-256` · constant · ×9 files · ×11 uses

```tsx
export const PlotElement
```

Renders a figure the `sandbox_plot` tool produced. Theme values remain defaults the model can
 override; dimensions and hover behavior are controlled by the chat host. Memoized: canvas
 pan/zoom re-renders its host every frame while the figure stays the same object.

<a id="interface-hasFormula"></a>

**`hasFormula`** · `src/frontend/components/content/PlotElement.tsx:54-58` · function · ×0 files · ×0 uses

```tsx
export function hasFormula(figurePart: unknown): boolean
```

Whether any text in a figure, or in a part of one, holds a `$…$` formula.
