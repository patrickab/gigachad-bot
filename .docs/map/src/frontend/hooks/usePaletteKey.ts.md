# `src/frontend/hooks/usePaletteKey.ts`

Signals a change of the custom theme to code that draws with the app's colours itself.

Consumes:
- The `data-palette` attribute of the document root, which the theme code is to set once colours rest, not on each slider step

Provides:
- A key that changes with that attribute, empty on the server

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/terminalSlot.ts`](../features/editor/terminalSlot.ts.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoCanvas.tsx`](../features/pi/repo-map/RepoCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePaletteKey`](#interface-usePaletteKey) | function | ×6 | ×7 | A key that changes with the custom theme, once its colors rest rather than on every step of a slider. | `src/frontend/hooks/usePaletteKey.ts:13-15` |

<a id="interface-usePaletteKey"></a>

**`usePaletteKey`** · `src/frontend/hooks/usePaletteKey.ts:13-15` · function · ×6 files · ×7 uses

```ts
export function usePaletteKey(): string
```

A key that changes with the custom theme, once its colors rest rather than on every step of a slider.
