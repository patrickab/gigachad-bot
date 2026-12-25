# `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`

Turns text the user selects and copies from the chat back into its markdown source.

A native copy of rendered markdown loses headings, code fences and formulas. This rebuilds them from the page, for a selection inside one text and for one that spans several messages.

Consumes:
- `data-code-language` and `data-markdown-source` attributes set by the code and diagram renderers
- `data-markdown-root` on every rendered markdown text
- The LaTeX annotation KaTeX puts inside its formulas

Provides:
- Markdown for a selection, or null when nothing is selected or nothing of the selection can be copied
- A document-wide copy handler for selections no single text contains
- Code fences whose backtick run is longer than any inside the code

Invariants:
- Renderers keep these attributes: without them a diagram or code block copies wrongly or not at all
- The copy handler leaves inputs, editors, already handled events and selections without rendered markdown to the browser

Facts:
- Escaping is turned off on purpose, or `snake_case` would copy as `snake\_case`
- A formula touched by the selection is copied whole, because part of one has no LaTeX source
- When the selection covers an element's whole text, that element's syntax is included, e.g. a heading's `#`
- A table selected without its header gets it added, since rows alone are no markdown table
- Closed toggles of the interface are left out, closed toggles inside a text are kept
- Buttons, svg, `.select-none` and aria-hidden elements are dropped: content marked that way cannot be copied

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fenceCode`](#interface-fenceCode) | function | ×7 | ×6 | Fence `code` with a backtick run longer than any run inside it. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` |
| [`selectionToMarkdown`](#interface-selectionToMarkdown) | function | ×3 | ×2 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:142-151` |
| [`copyAcrossTexts`](#interface-copyAcrossTexts) | function | ×2 | ×1 | Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one. Leaves… | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:157-168` |

<a id="interface-fenceCode"></a>

**`fenceCode`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` · function · ×7 files · ×6 uses

```ts
export function fenceCode(language: string, code: string): string
```

Fence `code` with a backtick run longer than any run inside it.

<a id="interface-selectionToMarkdown"></a>

**`selectionToMarkdown`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:142-151` · function · ×3 files · ×2 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

<a id="interface-copyAcrossTexts"></a>

**`copyAcrossTexts`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:157-168` · function · ×2 files · ×1 uses

```ts
export function copyAcrossTexts(event: ClipboardEvent): void
```

Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one.
Leaves editors and selections without rendered markdown to the browser.
