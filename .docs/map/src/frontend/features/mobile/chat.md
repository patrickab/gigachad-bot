# `src/frontend/features/mobile/chat`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`ChatConversation.tsx`](chat/ChatConversation.tsx.md) | One saved chat at phone width: its messages with the thread view's transcript parts, and the composer with the model… |
| [`ChatModelPicker.tsx`](chat/ChatModelPicker.tsx.md)   | The phone's model picker of a chat: a native select over the model catalog, one group per provider in the saved order. |
| [`useChatSession.ts`](chat/useChatSession.ts.md)       | One saved chat on the phone: its history read once, a turn sent at a time with its reply streamed in, saved after it. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/m/chat/`](../../app/m/chat.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatConversation`](chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` |
| [`useChatSession`](chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:56-113` |

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:56-113` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
