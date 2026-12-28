# `src/frontend/packages/chat-ui/src/previewHead.ts`

Cuts a long answer to its beginning for a collapsed chat card, until the reader scrolls or focuses the preview.

A collapsed card shows only a small part of the answer. This lets it render just the head and the whole answer once the reader interacts with the preview.

Consumes:
- The preview's scroll region, found by its class `gc-turn-preview-scroll`

Provides:
- A markdown head cut at a blank line outside code fences and math blocks, so it parses like the start of the whole
- A flag that turns true at the first scroll or focus in the preview and stays true

Invariants:
- The head stays longer than the visible preview, or there is nothing to scroll and the full answer cannot be reached that way

Facts:
- A block still open at four times the limit is cut at a line end, so the head can end inside a fence
- Fence tracking only toggles: a ``` line inside a ~~~ block counts as its end

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_HEAD_CHARS`](#interface-PREVIEW_HEAD_CHARS) | constant | ×3 | ×2 | A few times what the preview shows, so that it can still scroll. | `src/frontend/packages/chat-ui/src/previewHead.ts:5` |
| [`previewHead`](#interface-previewHead) | function | ×3 | ×2 | The start of `markdown`, a little more than `limit` characters: it ends between two blocks, so it parses like the start… | `src/frontend/packages/chat-ui/src/previewHead.ts:13-26` |
| [`usePreviewInteraction`](#interface-usePreviewInteraction) | function | ×2 | ×1 | `full` turns true with the reader's first scroll or focus in a collapsed turn's preview. `attach` is the ref of an… | `src/frontend/packages/chat-ui/src/previewHead.ts:32-46` |

<a id="interface-PREVIEW_HEAD_CHARS"></a>

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/previewHead.ts:5` · constant · ×3 files · ×2 uses

```ts
export const PREVIEW_HEAD_CHARS
```

A few times what the preview shows, so that it can still scroll.

<a id="interface-previewHead"></a>

**`previewHead`** · `src/frontend/packages/chat-ui/src/previewHead.ts:13-26` · function · ×3 files · ×2 uses

```ts
export function previewHead(markdown: string, limit: number = PREVIEW_HEAD_CHARS): string
```

The start of `markdown`, a little more than `limit` characters: it ends between two blocks, so it parses like the start of the whole.
A code fence or `$$` block that runs past four times the limit is cut at a line end.

<a id="interface-usePreviewInteraction"></a>

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/previewHead.ts:32-46` · function · ×2 files · ×1 uses

```ts
export function usePreviewInteraction(): { full: boolean; attach: (host: HTMLElement | null) => (() => void) | undefined }
```

`full` turns true with the reader's first scroll or focus in a collapsed turn's preview.
`attach` is the ref of an element inside `TurnPreview`'s scroll region.
