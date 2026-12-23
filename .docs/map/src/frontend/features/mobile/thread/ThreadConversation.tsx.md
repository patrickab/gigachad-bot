# `src/frontend/features/mobile/thread/ThreadConversation.tsx`

One agent thread at phone width (contract mobile-ui): live transcript, open dialog and secret requests, held follow-ups…

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](ThreadModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](TranscriptList.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../../threads/useThreadFollowUps.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/thread/page.tsx`](../../../app/m/thread/page.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../workbench/DocumentChatSheet.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadConversation`](#interface-ThreadConversation) | function | ×2 | ×2 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:54-107` |

<a id="interface-ThreadConversation"></a>

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:54-107` · function · ×2 files · ×2 uses

```tsx
export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps)
```
