# `src/frontend/components/content/PlotElement.tsx`

Shows an interactive chart produced by an agent's plot tool, with zoom, fullscreen and PNG download.

The agent supplies a Plotly figure; this component decides its size, theme and gestures so charts fit the app wherever they appear. The charting library loads only when a chart is actually shown.

Consumes:
- A figure of data, layout and optional frames from the `sandbox_plot` tool
- The app's theme name and CSS colors, applied through the plot theme helpers

Provides:
- A chart that follows its host's width, or also its height in fill mode and in fullscreen
- PNG export on the page's background color, although the live chart is transparent

Invariants:
- MathJax must be loaded before a chart whose text holds `$…$` is drawn: Plotly looks for the global each time it draws a text, not when it initializes
- The config object and the empty trace list must stay module-level: a new identity redraws the chart on every render of the host
- The chart is not mounted until the host has a width above zero

State:
- The measured host size and the fullscreen flag live in React state

Facts:
- MathJax (2 MB) loads before every first chart, also one without formulas, and Plotly starts loading only after it
- MathJax runs with its default configuration, so on load it typesets the whole page once: `$$…$$` and `\(…\)` in any text outside code and text fields is replaced in the DOM React manages
- Fill mode needs a parent with a definite height
- Trackpad pinches (trusted ctrl+wheel events) are swallowed, since Plotly would zoom too slowly and the browser would zoom the page
- Touch pinches are replayed as synthetic wheel events; the untrusted flag and missing ctrl key let them pass the swallowing handler
- Two-finger touches are hidden from Plotly, whose own drag would rotate or pan during a pinch
- The export temporarily changes the live chart's background and restores it even when the download fails

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/plotTheme.ts`](plotTheme.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](../../features/notebook/outputRenderers.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotElement`](#interface-PlotElement) | constant | ×6 | ×7 | Renders a figure the `sandbox_plot` tool produced. Theme values remain defaults the model can override; dimensions and… | `src/frontend/components/content/PlotElement.tsx:58-193` |

<a id="interface-PlotElement"></a>

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:58-193` · constant · ×6 files · ×7 uses

```tsx
export const PlotElement
```

Renders a figure the `sandbox_plot` tool produced. Theme values remain defaults the model can
 override; dimensions and hover behavior are controlled by the chat host. Memoized: canvas
 pan/zoom re-renders its host every frame while the figure stays the same object.
