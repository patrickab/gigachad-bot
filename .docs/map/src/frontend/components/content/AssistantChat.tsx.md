# `src/frontend/components/content/AssistantChat.tsx`

?

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Composer.tsx`](../ui/Composer.tsx.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantChat`](#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer of an assistant chat. `renderActions` adds controls under finished replies.… | `src/frontend/components/content/AssistantChat.tsx:164-218` |
| [`SendStopButton`](#interface-SendStopButton) | function | ×2 | ×2 | Stop button while streaming, otherwise the send button. | `src/frontend/components/content/AssistantChat.tsx:143-161` |
| [`useAssistantChat`](#interface-useAssistantChat) | function | ×2 | ×2 | Stateless-backend chat: the whole history and `systemPrompt` go with every turn. | `src/frontend/components/content/AssistantChat.tsx:96-120` |
| [`useOneShotStream`](#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question. `appendErrors` shows a failed stream as an error line, otherwise `ask` rejects. | `src/frontend/components/content/AssistantChat.tsx:123-140` |
| [`AssistantChatState`](#interface-AssistantChatState) | interface | ×0 | ×0 |  | `src/frontend/components/content/AssistantChat.tsx:88-93` |
| [`AssistantMessage`](#interface-AssistantMessage) | interface | ×0 | ×0 |  | `src/frontend/components/content/AssistantChat.tsx:10-13` |

<a id="interface-AssistantChat"></a>

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:164-218` · function · ×2 files · ×2 uses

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

Message list and composer of an assistant chat. `renderActions` adds controls under finished replies. `surfaceClassName` lifts user messages off their host.

<a id="interface-SendStopButton"></a>

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:143-161` · function · ×2 files · ×2 uses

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

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:96-120` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

Stateless-backend chat: the whole history and `systemPrompt` go with every turn.

<a id="interface-useOneShotStream"></a>

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:123-140` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string, { appendErrors }: { appendErrors: boolean })
```

One streamed reply to a single question. `appendErrors` shows a failed stream as an error line, otherwise `ask` rejects.

<a id="interface-AssistantChatState"></a>

**`AssistantChatState`** · `src/frontend/components/content/AssistantChat.tsx:88-93` · interface · ×0 files · ×0 uses

```tsx
export interface AssistantChatState
```

<a id="interface-AssistantMessage"></a>

**`AssistantMessage`** · `src/frontend/components/content/AssistantChat.tsx:10-13` · interface · ×0 files · ×0 uses

```tsx
export interface AssistantMessage
```
