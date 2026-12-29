# `src/frontend/app/m/chat/page.tsx`

The phone page `/m/chat` that shows one saved chat as a conversation.
Entry: Phone chat page `/m/chat?file=`

Consumes:
- The `file` parameter: the chat's history file

Provides:
- The chat under its own title, with a way back to the sessions list

Facts:
- The screen is keyed by the history file, so another chat's address starts with fresh state
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/chat/`](../chat.md)

## Imports

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../../../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../../../features/mobile/ui.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/chat/page.tsx:35-41` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/chat/page.tsx:35-41` · function · ×0 files · ×0 uses

```tsx
export default function MobileChatPage()
```
