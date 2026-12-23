# `src/frontend/features/mobile/thread`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`ThreadConversation.tsx`](thread/ThreadConversation.tsx.md) | One agent thread at phone width (contract mobile-ui): live transcript, open dialog and secret requests, held follow-ups… |
| [`ThreadModelPicker.tsx`](thread/ThreadModelPicker.tsx.md)   | The phone's model picker of an agent thread: a native select over the harness catalog's models, grouped by harness. |
| [`ThreadRequests.tsx`](thread/ThreadRequests.tsx.md)         | What an agent thread waits on the user for, answerable at phone width: its open extension dialog (select, confirm,… |
| [`TranscriptList.tsx`](thread/TranscriptList.tsx.md)         | The phone's scrolling transcript of one agent thread, smooth on thousands of items without a virtualization library. |
| [`transcriptParts.tsx`](thread/transcriptParts.tsx.md)       | The phone's transcript building blocks (contract mobile-ui): messages as markdown, folded reasoning, one-line tool… |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/thread/`](../../app/m/thread.md)
- [`src/frontend/features/mobile/chat/`](chat.md)
- [`src/frontend/features/mobile/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadConversation`](thread/ThreadConversation.tsx.md#interface-ThreadConversation) | function | ×2 | ×2 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:54-100` |
| [`AssistantMessage`](thread/transcriptParts.tsx.md#interface-AssistantMessage) | function | ×1 | ×1 | The agent's reply as markdown; `streaming` while it is still being written. | `src/frontend/features/mobile/thread/transcriptParts.tsx:63-69` |
| [`ToolCallRow`](thread/transcriptParts.tsx.md#interface-ToolCallRow) | function | ×1 | ×1 | One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made. | `src/frontend/features/mobile/thread/transcriptParts.tsx:167-182` |
| [`UserMessage`](thread/transcriptParts.tsx.md#interface-UserMessage) | function | ×1 | ×1 | The user's message: a right-aligned bubble with its markdown, attached images and context labels. | `src/frontend/features/mobile/thread/transcriptParts.tsx:44-60` |

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:54-100` · function · ×2 files · ×2 uses

```tsx
export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps)
```

**`AssistantMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:63-69` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean })
```

The agent's reply as markdown; `streaming` while it is still being written.

**`ToolCallRow`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:167-182` · function · ×1 files · ×1 uses

```tsx
export function ToolCallRow({ name, input, output, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps)
```

One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made.

**`UserMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:44-60` · function · ×1 files · ×1 uses

```tsx
export function UserMessage({ text, images = [], contextLabels = [] }: { text: string; images?: readonly ThreadImage[]; contextLabels?: readonly string[] })
```

The user's message: a right-aligned bubble with its markdown, attached images and context labels.
