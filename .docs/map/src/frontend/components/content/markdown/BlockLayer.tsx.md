# `src/frontend/components/content/markdown/BlockLayer.tsx`

Lets the user edit a rendered markdown document in place, one paragraph, heading or list at a time.

A click on a rendered block, or the pencil shown beside it on hover, opens that block's markdown source in a text field over it. It sits beside the rendered blocks with its own state, so hovering and typing never re-render the markdown.

Consumes:
- The rendered markdown root's direct block elements, matched by order to blocks of the source
- List key handling from the shared chat-ui package

Provides:
- Edits written back as the whole source with only that block replaced
- A cancel function handed to the host while a block is open

Invariants:
- Editing is offered only when rendered blocks and source blocks match one to one
- Blocks must be the direct children of the root's first `div` level, as Streamdown renders them
- Saving a changed block replaces only a whole source block with exactly the original text, never a part of a block

State:
- The open block with its original and edited text, and the hovered block

Facts:
- The source may change under an open block: with no block of exactly the original text left, saving writes nothing and the editor stays open
- Among several blocks with the original text, the one whose start is nearest to where the edited block began is replaced
- A source changed to hold `\[…\]` or `\(…\)` math has no block positions, so a changed block cannot be saved and stays open
- The rendered block is hidden, not removed, and given the editor's height so the text below moves along
- Links, form fields, images, tables and diagrams keep their own click and do not open the block
- Ctrl/Cmd+S saves the block and still reaches the host's shortcut; Ctrl/Cmd+Enter does not

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/sourceBlocks.ts`](sourceBlocks.ts.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](../../ui/composerEditor/liveMath.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownDraft.ts`](../../ui/composerEditor/markdownDraft.ts.md)
- [`src/frontend/components/ui/composerEditor/markdownEditing.ts`](../../ui/composerEditor/markdownEditing.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BlockLayer`](#interface-BlockLayer) | function | ×0 | ×0 |  | `src/frontend/components/content/markdown/BlockLayer.tsx:100-184` |

<a id="interface-BlockLayer"></a>

**`BlockLayer`** · `src/frontend/components/content/markdown/BlockLayer.tsx:100-184` · function · ×0 files · ×0 uses

```tsx
export function BlockLayer({ root, readSource, writeSource, savesWhileTyping = false, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  savesWhileTyping?: boolean
  onEditingChange?: (cancel: (() => void) | null) => void
})
```
