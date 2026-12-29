# `src/frontend/features/mobile/useFollowBottom.ts`

Keeps a scrolling conversation at its newest line while the reader is there; scrolled up, the view stays put.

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
