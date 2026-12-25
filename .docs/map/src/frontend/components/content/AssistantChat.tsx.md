# `src/frontend/components/content/AssistantChat.tsx`

Reusable small assistant chat: streams model replies and shows the message list with a composer.

Side assistants that need no stored thread use this: the backend keeps nothing, so the browser sends the whole history and the system prompt with every turn. It comes as a full chat, as a single question with one streamed answer, and as a shared send/stop button.

Consumes:
- The chat stream of the frontend's API client: `token` events carry text, `done` completes the reply, an `error` event fails it
- A model name and system prompt chosen by the host

Provides:
- A multi-turn chat whose state lives in the calling component, separate from the view that draws it
- A one-question stream that reports a failure as the text's last line or as a separate error, as the caller chooses
- At most one reply streams at a time per chat; a send during streaming is ignored
- The pacing of streamed text, at most one update per 60 ms plus a last one as soon as the stream ends, which the editor's image-to-LaTeX stream uses too

Invariants:
- A running stream is aborted when its owner unmounts, and an abort is never reported as an error
- A failed reply offers no host actions: its text is partial and ends with the error, so applying it would damage a document
- The history sent excludes the new user message, which travels separately

State:
- Messages live in React state only and are lost when the owner unmounts

Facts:
- A stream that ends without `done` counts as failed, like an `error` event or a lost connection
- A failed reply's text, error line included, goes to the model as history with the next turn
- A reply the user stopped is not failed: its partial text still offers the host's actions
- In the message list, a reply stopped before any text stays a lone `…`
- Each request gets a fresh random chat id, also within one conversation
- Tokens are collected in a mutable object and copied to state on a flush, so state lags the stream between flushes
- Each flush replaces the last message of the list, which relies on nothing else being appended while a reply streams
- Stop marks the chat as idle at once; the one-shot stream's plain abort leaves it streaming until the stream has ended

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Composer.tsx`](../ui/Composer.tsx.md)
- [`src/frontend/lib/answerSegments.ts`](../../lib/answerSegments.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../../features/editor/useOcrStream.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantChat`](#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed… | `src/frontend/components/content/AssistantChat.tsx:191-249` |
| [`SendStopButton`](#interface-SendStopButton) | function | ×2 | ×2 | Stop button while streaming, otherwise the send button. | `src/frontend/components/content/AssistantChat.tsx:170-188` |
| [`useAssistantChat`](#interface-useAssistantChat) | function | ×2 | ×2 | Stateless-backend chat: the whole history and `systemPrompt` go with every turn. | `src/frontend/components/content/AssistantChat.tsx:118-145` |
| [`useOneShotStream`](#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`,… | `src/frontend/components/content/AssistantChat.tsx:148-167` |
| [`createFlush`](#interface-createFlush) | function | ×1 | ×1 | Throttle flushes to one per FLUSH_MS. `final` runs a pending flush at once, without one it does nothing. | `src/frontend/components/content/AssistantChat.tsx:48-64` |
| [`AssistantChatState`](#interface-AssistantChatState) | interface | ×0 | ×0 |  | `src/frontend/components/content/AssistantChat.tsx:110-115` |
| [`AssistantMessage`](#interface-AssistantMessage) | interface | ×0 | ×0 |  | `src/frontend/components/content/AssistantChat.tsx:18-23` |

<a id="interface-AssistantChat"></a>

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:191-249` · function · ×2 files · ×2 uses

```tsx
export function AssistantChat({ chat, inputLabel, placeholder = "Message", disabled = false, surfaceClassName = "bg-surface", renderActions }: {
  chat: AssistantChatState
  inputLabel: string
  placeholder?: string
  disabled?: boolean
  surfaceClassName?: string
  renderActions?: (content: string) => ReactNode
})
```

Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed ones. `surfaceClassName` lifts user messages off their host.

<a id="interface-SendStopButton"></a>

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:170-188` · function · ×2 files · ×2 uses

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

Stop button while streaming, otherwise the send button.

<a id="interface-useAssistantChat"></a>

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:118-145` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

Stateless-backend chat: the whole history and `systemPrompt` go with every turn.

<a id="interface-useOneShotStream"></a>

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:148-167` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string, { appendErrors }: { appendErrors: boolean })
```

One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`, otherwise `error`.

<a id="interface-createFlush"></a>

**`createFlush`** · `src/frontend/components/content/AssistantChat.tsx:48-64` · function · ×1 files · ×1 uses

```tsx
export function createFlush(onFlush: () => void)
```

Throttle flushes to one per FLUSH_MS. `final` runs a pending flush at once, without one it does nothing.

<a id="interface-AssistantChatState"></a>

**`AssistantChatState`** · `src/frontend/components/content/AssistantChat.tsx:110-115` · interface · ×0 files · ×0 uses

```tsx
export interface AssistantChatState
```

<a id="interface-AssistantMessage"></a>

**`AssistantMessage`** · `src/frontend/components/content/AssistantChat.tsx:18-23` · interface · ×0 files · ×0 uses

```tsx
export interface AssistantMessage
```
