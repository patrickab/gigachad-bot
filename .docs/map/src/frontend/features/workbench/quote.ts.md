# `src/frontend/features/workbench/quote.ts`

Turns lines selected in Neovim into a quote for the chat draft, with file name and line range.

Consumes:
- A Neovim selection with its file, line range and text

Provides:
- The file name and lines, the text as a fenced code block, then a blank line to type below

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/features/editor/NeovimEditor.tsx`](../editor/NeovimEditor.tsx.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`quoteSelection`](#interface-quoteSelection) | function | ×2 | ×2 | The composer draft for `selection`: `name:start-end` of the file it was picked in, over the lines fenced as `language`,… | `src/frontend/features/workbench/quote.ts:6-8` |

<a id="interface-quoteSelection"></a>

**`quoteSelection`** · `src/frontend/features/workbench/quote.ts:6-8` · function · ×2 files · ×2 uses

```ts
export function quoteSelection(selection: NeovimSelection, language: string): string
```

The composer draft for `selection`: `name:start-end` of the file it was picked in, over the lines fenced as `language`, then a blank line to type below.
