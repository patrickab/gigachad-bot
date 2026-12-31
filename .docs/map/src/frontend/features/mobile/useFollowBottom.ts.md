# `src/frontend/features/mobile/useFollowBottom.ts`

Keeps a phone conversation scrolled to its newest line while the reader is at the bottom.

Consumes:
- A scrolling element and its content list, given the returned refs by the caller

Provides:
- A reader who scrolled up is left where they are
- A following reader stays following when content grows before the scroll event arrives
- The view follows when the scroller or the content changes size, as when the keyboard opens or the message field grows
- A check whether the reader moved the view up from the end, which a caller can ask before the scroll event arrives

Invariants:
- The caller reports every scroll through `trackReader` and calls `followBottom` in a layout effect of the content

State:
- Refs, not React state: whether the reader is followed, and the `scrollTop` last noted as the end

Facts:
- Both elements must be rendered when the hook's owner mounts: the size observer is attached once and not retried
- Within 48 px of the end still counts as reading the newest line; further away a follower is dropped only if `scrollTop` also moved up from the noted end, as grown content leaves it unchanged
- The noted end is kept while a follower is more than 1 px above it, so small upward scrolls add up instead of resetting it
- When a reader who was not followed is tracked, the noted end is the content's end, not their `scrollTop`: one who comes to rest within 48 px above it is followed again but still counts as scrolled up

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](thread/TranscriptList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFollowBottom`](#interface-useFollowBottom) | function | ×2 | ×2 | Give `scrollerRef` to the scrolling element and `listRef` to its content. | `src/frontend/features/mobile/useFollowBottom.ts:10-50` |

<a id="interface-useFollowBottom"></a>

**`useFollowBottom`** · `src/frontend/features/mobile/useFollowBottom.ts:10-50` · function · ×2 files · ×2 uses

```ts
export function useFollowBottom()
```

Give `scrollerRef` to the scrolling element and `listRef` to its content.
