# `src/frontend/features/mobile/thread`

An agent's conversation on the phone: live transcript, its questions to the user, message field and model choice.

The phone's thread page and the chat sheet of a workbench document both show this conversation, and the phone's saved chats reuse its message and tool call pieces. Thread state and actions, the list of waiting messages and the line telling what the agent does now are the ones shared with the desktop; the transcript, the request cards and the message field are the phone's own, built for touch and for transcripts of thousands of items. A sent message starts a turn, steers the running one or is queued as a follow-up; the engine holds what the agent has not read yet, and the user can change it until the engine hands it to the agent. Messages an outdated engine refused are held in the browser, in a store shared per thread; once sending a held message has failed, newer messages are held behind it until it goes out. Stop puts the texts of waiting messages back into the draft. The transcript alone redraws as text streams in; the parts around it follow single fields of the thread, such as status, model, connection, waiting messages and the open question.

## Boundaries

- Must not use the desktop's transcript renderers: a new kind of transcript entry needs its own rendering here
- Must not copy thread state: it is read on every render, so a resumed thread redraws without loss or repetition
- The message and tool call pieces must keep taking plain values, because the phone's chat view uses them without an agent thread

## Where to change

- Show a new kind of transcript entry or change how one looks: `src/frontend/features/mobile/thread/transcriptParts.tsx`
- Change when a message goes to the engine and when the browser holds it: `src/frontend/features/mobile/thread/ThreadConversation.tsx`
- Fix scroll jumps or slowness in long transcripts: `src/frontend/features/mobile/thread/TranscriptList.tsx`
- Support a new kind of question from an agent: `src/frontend/features/mobile/thread/ThreadRequests.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`ThreadConversation.tsx`](thread/ThreadConversation.tsx.md) | An agent's conversation on the phone: live transcript, questions it asks, message field and model choice. |
| [`ThreadModelPicker.tsx`](thread/ThreadModelPicker.tsx.md)   | Lets the phone user choose the model an agent thread runs on, grouped by harness. |
| [`ThreadRequests.tsx`](thread/ThreadRequests.tsx.md)         | Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets. |
| [`TranscriptList.tsx`](thread/TranscriptList.tsx.md)         | The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items. |
| [`transcriptParts.tsx`](thread/transcriptParts.tsx.md)       | How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context. |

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
| [`ThreadConversation`](thread/ThreadConversation.tsx.md#interface-ThreadConversation) | function | ×2 | ×2 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:77-142` |
| [`AssistantMessage`](thread/transcriptParts.tsx.md#interface-AssistantMessage) | function | ×1 | ×1 | The agent's reply as markdown; `streaming` while it is still being written. | `src/frontend/features/mobile/thread/transcriptParts.tsx:63-69` |
| [`ToolCallRow`](thread/transcriptParts.tsx.md#interface-ToolCallRow) | function | ×1 | ×1 | One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made. | `src/frontend/features/mobile/thread/transcriptParts.tsx:167-182` |
| [`UserMessage`](thread/transcriptParts.tsx.md#interface-UserMessage) | function | ×1 | ×1 | The user's message: a right-aligned bubble with its markdown, attached images and context labels. | `src/frontend/features/mobile/thread/transcriptParts.tsx:44-60` |

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:77-142` · function · ×2 files · ×2 uses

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
