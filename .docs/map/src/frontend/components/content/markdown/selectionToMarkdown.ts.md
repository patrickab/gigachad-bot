# `src/frontend/components/content/markdown/selectionToMarkdown.ts`

Copy as markdown: turns a selection in rendered markdown back into its source, for LaTeXMarkdown.tsx and quoted…

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../../../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`selectionToMarkdown`](#interface-selectionToMarkdown) | function | ×3 | ×3 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` |
| [`copyAcrossTexts`](#interface-copyAcrossTexts) | function | ×1 | ×1 | Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one. Leaves… | `src/frontend/components/content/markdown/selectionToMarkdown.ts:154-165` |

<a id="interface-selectionToMarkdown"></a>

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` · function · ×3 files · ×3 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

<a id="interface-copyAcrossTexts"></a>

**`copyAcrossTexts`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:154-165` · function · ×1 files · ×1 uses

```ts
export function copyAcrossTexts(event: ClipboardEvent): void
```

Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one.
Leaves editors and selections without rendered markdown to the browser.
