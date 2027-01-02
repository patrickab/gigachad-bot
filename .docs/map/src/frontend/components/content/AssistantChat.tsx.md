# `src/frontend/components/content/AssistantChat.tsx`

Reusable small assistant chat: streams model replies and shows the message list with a composer.

Side assistants that need no stored thread use this: the backend keeps nothing, so the browser sends the whole history and the system prompt with every turn. It comes as a full chat, as a single question with one streamed answer, and as a shared send/stop button.

Consumes:
- The shared reply stream of the chat turn: folding, retrying a dead connection, history building, update pacing and the `failure` it sets on a reply
- A model name and system prompt chosen by the host

Provides:
- A multi-turn chat whose state lives in the calling component, separate from the view that draws it
- A failed reply shows what arrived and, below it, the failure as an error text
- A one-question stream that returns a failure as a separate error and keeps in its text what arrived
- At most one reply streams at a time per chat; a send during streaming is ignored

Invariants:
- A running stream is aborted when its owner unmounts, and an abort is never reported as an error
- A failed reply offers no host actions: its text is partial, so applying it would damage a document

State:
- Messages live in React state only and are lost when the owner unmounts

Facts:
- The failure is a field of the reply beside its text, so it does not go to the model with the next turn; a reply that failed before any answer text is left out of the history
- In the message list, a reply stopped before any text stays a lone `…`
- A reply the user stopped is not failed: its partial text still offers the host's actions
- Each request gets a fresh random chat id, also within one conversation
- The reply is mutated in place and copied to state on a paced flush, so state lags the stream between flushes
- Each flush replaces the last message of the list, which relies on nothing else being appended while a reply streams
- Stop marks the chat as idle at once; the one-shot stream's plain abort leaves it streaming until the stream has ended

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Composer.tsx`](../ui/Composer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../ui/ErrorText.tsx.md)
- [`src/frontend/lib/answerSegments.ts`](../../lib/answerSegments.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantChat`](#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer. `renderActions` adds controls under finished replies, not under failed ones;… | `src/frontend/components/content/AssistantChat.tsx:120-180` |
| [`useAssistantChat`](#interface-useAssistantChat) | function | ×2 | ×2 | A chat whose whole history and `systemPrompt` go with every turn; nothing is stored. | `src/frontend/components/content/AssistantChat.tsx:53-76` |
| [`useOneShotStream`](#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question; when it fails, `text` keeps what arrived. | `src/frontend/components/content/AssistantChat.tsx:79-97` |
| [`SendStopButton`](#interface-SendStopButton) | function | ×1 | ×1 |  | `src/frontend/components/content/AssistantChat.tsx:99-117` |
| [`AssistantChatState`](#interface-AssistantChatState) | interface | ×0 | ×0 |  | `src/frontend/components/content/AssistantChat.tsx:45-50` |

<a id="interface-AssistantChat"></a>

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:120-180` · function · ×2 files · ×2 uses

```tsx
export function AssistantChat({ chat, inputLabel, placeholder, disabled = false, surfaceClassName = "bg-surface", renderActions }: {
  chat: AssistantChatState
  inputLabel: string
  placeholder?: string
  disabled?: boolean
  surfaceClassName?: string
  renderActions?: (content: string) => ReactNode
})
```

Message list and composer. `renderActions` adds controls under finished replies, not under failed ones; `surfaceClassName` is the background of the user's messages.

<a id="interface-useAssistantChat"></a>

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:53-76` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

A chat whose whole history and `systemPrompt` go with every turn; nothing is stored.

<a id="interface-useOneShotStream"></a>

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:79-97` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string)
```

One streamed reply to a single question; when it fails, `text` keeps what arrived.

<a id="interface-SendStopButton"></a>

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:99-117` · function · ×1 files · ×1 uses

```tsx
export function SendStopButton({ isStreaming, onStop, onSend, disabled, sendLabel = "Send to assistant", className, iconClassName }: {
  isStreaming: boolean
  onStop: () => void
  onSend: () => void
  disabled: boolean
  sendLabel?: string
  className: string
  iconClassName: string
})
```

<a id="interface-AssistantChatState"></a>

**`AssistantChatState`** · `src/frontend/components/content/AssistantChat.tsx:45-50` · interface · ×0 files · ×0 uses

```tsx
export interface AssistantChatState
```
