# `src/frontend/features/mobile/chat/useChatSession.ts`

One saved chat on the phone: its history read once, a turn sent at a time with its reply streamed in, saved after it.

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/chatTurn.ts`](../../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/chat/page.tsx`](../../../app/m/chat/page.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](ChatConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatSession`](#interface-ChatSession) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:23-34` |
| [`useChatSession`](#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:53-110` |

<a id="interface-ChatSession"></a>

**`ChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:23-34` · interface · ×1 files · ×1 uses

```ts
export interface ChatSession
```

<a id="interface-useChatSession"></a>

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:53-110` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
