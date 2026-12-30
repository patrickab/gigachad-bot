# `src/frontend/features/editor/useMarkdownDocument.ts`

One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere…

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/usePreviewEdits.ts`](usePreviewEdits.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useMarkdownDocument`](#interface-useMarkdownDocument) | function | ×1 | ×1 | Edit the Markdown file at `path`. | `src/frontend/features/editor/useMarkdownDocument.ts:34-91` |
| [`MarkdownDocument`](#interface-MarkdownDocument) | interface | ×0 | ×0 |  | `src/frontend/features/editor/useMarkdownDocument.ts:12-24` |

<a id="interface-useMarkdownDocument"></a>

**`useMarkdownDocument`** · `src/frontend/features/editor/useMarkdownDocument.ts:34-91` · function · ×1 files · ×1 uses

```ts
export function useMarkdownDocument(path: string, report: (notice: string | null) => void): MarkdownDocument
```

Edit the Markdown file at `path`.

- An edit is merged with what others wrote since. On the same lines it is refused
- A refused page edit disappears. Refused typed text stays and is stored only by `save`, which replaces the other text
- Typed text is also stored when the document closes, except refused text
- Another `path` is the same file renamed

<a id="interface-MarkdownDocument"></a>

**`MarkdownDocument`** · `src/frontend/features/editor/useMarkdownDocument.ts:12-24` · interface · ×0 files · ×0 uses

```ts
export interface MarkdownDocument
```
