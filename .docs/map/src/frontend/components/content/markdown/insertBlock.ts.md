# `src/frontend/components/content/markdown/insertBlock.ts`

Where a block that is inserted into a Markdown source goes.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/features/editor/MarkdownEditor.tsx`](../../../features/editor/MarkdownEditor.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](../../../features/zettelkasten/NoteEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withBlockBelow`](#interface-withBlockBelow) | function | ×2 | ×2 | `source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which… | `src/frontend/components/content/markdown/insertBlock.ts:6-11` |

<a id="interface-withBlockBelow"></a>

**`withBlockBelow`** · `src/frontend/components/content/markdown/insertBlock.ts:6-11` · function · ×2 files · ×2 uses

```ts
export function withBlockBelow(source: string, cursor: number | null, block: string): string
```

`source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which must stay first.
