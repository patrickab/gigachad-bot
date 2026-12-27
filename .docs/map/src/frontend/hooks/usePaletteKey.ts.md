# `src/frontend/hooks/usePaletteKey.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/terminalSlot.ts`](../features/editor/terminalSlot.ts.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePaletteKey`](#interface-usePaletteKey) | function | ×5 | ×6 | Changes when a custom theme came to rest (`lib/theme/customTheme.ts`): for code that reads role colors itself and… | `src/frontend/hooks/usePaletteKey.ts:12-14` |

<a id="interface-usePaletteKey"></a>

**`usePaletteKey`** · `src/frontend/hooks/usePaletteKey.ts:12-14` · function · ×5 files · ×6 uses

```ts
export function usePaletteKey(): string
```

Changes when a custom theme came to rest (`lib/theme/customTheme.ts`): for code that reads role colors itself and redraws expensively.
