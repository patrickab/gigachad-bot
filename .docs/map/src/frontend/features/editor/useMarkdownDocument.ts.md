# `src/frontend/features/editor/useMarkdownDocument.ts`

One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere…

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/ReplacedTexts.tsx`](../../components/ui/ReplacedTexts.tsx.md)
- [`src/frontend/features/editor/usePreviewEdits.ts`](usePreviewEdits.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useMarkdownDocument`](#interface-useMarkdownDocument) | function | ×1 | ×1 | Edit the Markdown file at `path`. | `src/frontend/features/editor/useMarkdownDocument.ts:36-105` |
| [`MarkdownDocument`](#interface-MarkdownDocument) | interface | ×0 | ×0 |  | `src/frontend/features/editor/useMarkdownDocument.ts:14-26` |

<a id="interface-useMarkdownDocument"></a>

**`useMarkdownDocument`** · `src/frontend/features/editor/useMarkdownDocument.ts:36-105` · function · ×1 files · ×1 uses

```ts
export function useMarkdownDocument(path: string, report: (notice: string | null) => void): MarkdownDocument
```

Edit the Markdown file at `path`.

- An edit is merged with what others wrote since. On the same lines their text wins, and a message offers the user's to copy
- Typed text is also stored when the document closes. When that fails, a message offers it to copy
- A file that is gone is not written anew. Typed text stays in the editor until it is left, then it is offered to copy like a page edit
- Another `path` is the same file renamed

<a id="interface-MarkdownDocument"></a>

**`MarkdownDocument`** · `src/frontend/features/editor/useMarkdownDocument.ts:14-26` · interface · ×0 files · ×0 uses

```ts
export interface MarkdownDocument
```
