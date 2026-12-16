# `src/frontend/packages/chat-ui/src/previewHead.ts`

?

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`previewHead`](#interface-previewHead) | function | ×3 | ×2 | The head of `markdown` for a collapsed turn's preview: cut at the first blank line past `limit` characters that is… | `src/frontend/packages/chat-ui/src/previewHead.ts:14-27` |
| [`usePreviewInteraction`](#interface-usePreviewInteraction) | function | ×3 | ×2 | Whether a collapsed turn's preview shows the whole answer: from the reader's first scroll or focus in it on. `attach`… | `src/frontend/packages/chat-ui/src/previewHead.ts:33-47` |
| [`PREVIEW_HEAD_CHARS`](#interface-PREVIEW_HEAD_CHARS) | constant | ×2 | ×1 | Characters of an answer a collapsed turn renders: a few times what its preview shows, so the preview can still scroll. | `src/frontend/packages/chat-ui/src/previewHead.ts:4` |

<a id="interface-previewHead"></a>

**`previewHead`** · `src/frontend/packages/chat-ui/src/previewHead.ts:14-27` · function · ×3 files · ×2 uses

```ts
export function previewHead(markdown: string, limit: number = PREVIEW_HEAD_CHARS): string
```

The head of `markdown` for a collapsed turn's preview: cut at the first blank line past `limit` characters that is
outside code fences and `$$` blocks, so the head parses like the start of the whole. Shorter markdown is returned as is.

A block still open four limits in is cut at a line end.

<a id="interface-usePreviewInteraction"></a>

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/previewHead.ts:33-47` · function · ×3 files · ×2 uses

```ts
export function usePreviewInteraction(): { full: boolean; attach: (host: HTMLElement | null) => (() => void) | undefined }
```

Whether a collapsed turn's preview shows the whole answer: from the reader's first scroll or focus in it on.
`attach` is the ref of an element inside `TurnPreview`'s scroll region.

<a id="interface-PREVIEW_HEAD_CHARS"></a>

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/previewHead.ts:4` · constant · ×2 files · ×1 uses

```ts
export const PREVIEW_HEAD_CHARS
```

Characters of an answer a collapsed turn renders: a few times what its preview shows, so the preview can still scroll.
