# `src/frontend/features/mobile/chat/ChatConversation.tsx`

A saved chat on the phone: its messages, the message field and the choice of model.

Consumes:
- The chat session state, which loads, sends and saves
- The draft store: the message on its way, the model picked for it, and the first message of a chat begun on the new-session screen
- The phone thread view's message and reasoning pieces and the chat's tool-call rows
- The shared split of an answer's stored content into reasoning and text
- The user setting that remembers the last used model

Provides:
- Follows new text while the reader is at the bottom and leaves the view alone when scrolled up
- Shows an answer's reasoning as closed folds and its text without the `<thought>` markup, in the order written, saved and while streaming
- Shows why a reply failed below what arrived of it
- Shows a message on its way dimmed until its reply begins
- Sends the waiting first message of a newly begun chat by itself once the chat is loaded, on the draft's model
- Marks `open_chat`, `new_session`, `send` and streaming for the performance records

State:
- A model picked here, in component state; it becomes the remembered last model only on send

Facts:
- The model is the one picked here, else the served one of the draft's model, or of the last used model when the draft has none
- While a reply streams only Stop is available: chats cannot be steered or take follow-ups
- Attachments of messages show as name labels only
- A remembered model the catalogue no longer serves counts as none, and sending then asks for a pick
- `send.own_message` is marked once the reply is requested, not at the dimmed preview, so the completion request keeps the trace of `send`
- Before sending a new chat's first message it hands the trace to `send`, because `new_session` may still be running

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](../../../components/content/VisualActions.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](newChat.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](useChatSession.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../thread/transcriptParts.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/mobile/useFollowBottom.ts`](../useFollowBottom.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/answerSegments.ts`](../../../lib/answerSegments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../../lib/models.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/m/chat/page.tsx`](../../../app/m/chat/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatConversation`](#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:124-173` |

<a id="interface-ChatConversation"></a>

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:124-173` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```
