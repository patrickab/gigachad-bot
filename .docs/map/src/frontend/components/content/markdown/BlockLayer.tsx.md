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
- Saving replaces the text last written: at its old place while the source before or after it is unchanged, else at a place holding it that cuts no block, the one nearest to where it was
- The host must keep the rendered text still while a block is open, or a half-typed code fence swallows what follows

State:
- The open block with its original and edited text, and the hovered block

Facts:
- The source may change under an open block: with neither the text last written nor the text as opened left, saving writes nothing and the editor stays open
- The rendered block is hidden, not removed, and given the editor's height so the text below moves along
- Links, form fields, images, tables and diagrams keep their own click and do not open the block
- Ctrl/Cmd+S saves the block and still reaches the host's shortcut; Ctrl/Cmd+Enter does not
- A host that sets `savesWhileTyping` gets the typed text every 250 ms and on Escape; an emptied block is written only when the editor closes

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
| [`BlockLayer`](#interface-BlockLayer) | function | ×0 | ×0 |  | `src/frontend/components/content/markdown/BlockLayer.tsx:95-184` |

<a id="interface-BlockLayer"></a>

**`BlockLayer`** · `src/frontend/components/content/markdown/BlockLayer.tsx:95-184` · function · ×0 files · ×0 uses

```tsx
export function BlockLayer({ root, readSource, writeSource, savesWhileTyping = false, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  savesWhileTyping?: boolean
  /** Gets what Escape does while a block is open, null once it closed. Meanwhile the rendered text must stay as it is. */
  onEditingChange?: (cancel: (() => void) | null) => void
})
```
