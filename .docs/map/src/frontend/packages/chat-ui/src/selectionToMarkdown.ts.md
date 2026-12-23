# `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`

?

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fenceCode`](#interface-fenceCode) | function | ×6 | ×5 | Fence `code` with a backtick run longer than any run inside it. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` |
| [`copyAcrossTexts`](#interface-copyAcrossTexts) | function | ×2 | ×1 | Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one. Leaves… | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:157-168` |
| [`selectionToMarkdown`](#interface-selectionToMarkdown) | function | ×2 | ×1 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:142-151` |

<a id="interface-fenceCode"></a>

**`fenceCode`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` · function · ×6 files · ×5 uses

```ts
export function fenceCode(language: string, code: string): string
```

Fence `code` with a backtick run longer than any run inside it.

<a id="interface-copyAcrossTexts"></a>

**`copyAcrossTexts`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:157-168` · function · ×2 files · ×1 uses

```ts
export function copyAcrossTexts(event: ClipboardEvent): void
```

Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one.
Leaves editors and selections without rendered markdown to the browser.

<a id="interface-selectionToMarkdown"></a>

**`selectionToMarkdown`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:142-151` · function · ×2 files · ×1 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.
