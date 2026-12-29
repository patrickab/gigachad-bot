# `src/frontend/features/mobile/useFollowBottom.ts`

Keeps a phone conversation scrolled to its newest line while the reader is at the bottom.

Consumes:
- A scrolling element and its content list, given the returned refs by the caller

Provides:
- A reader who scrolled up is left where they are
- The view follows when the scroller or the content changes size, as when the keyboard opens or the message field grows

Invariants:
- The caller reports every scroll through `trackReader` and calls `followBottom` in a layout effect of the content

Facts:
- Both elements must be rendered when the hook's owner mounts: the size observer is attached once and not retried
- Within 48 px of the end still counts as reading the newest line

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](thread/TranscriptList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFollowBottom`](#interface-useFollowBottom) | function | ×2 | ×2 | Give `scrollerRef` to the scrolling element and `listRef` to its content. | `src/frontend/features/mobile/useFollowBottom.ts:10-38` |

<a id="interface-useFollowBottom"></a>

**`useFollowBottom`** · `src/frontend/features/mobile/useFollowBottom.ts:10-38` · function · ×2 files · ×2 uses

```ts
export function useFollowBottom()
```

Give `scrollerRef` to the scrolling element and `listRef` to its content.
