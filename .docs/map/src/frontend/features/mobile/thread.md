# `src/frontend/features/mobile/thread`

One agent session on the phone: its live conversation, the changes of its worktree and the factory work it supervises.

The phone's thread page shows the session as one screen whose views are the chat, the changes and the factory work, the latter two for a session that has them; widgets, files and the app preview the session shows open above it. The chat sheet of a workbench document shows the conversation alone, and the phone's saved chats reuse its message and tool call pieces. Thread state and actions and the list of waiting messages are the ones shared with the desktop; the transcript, the notices, the request cards and the message field are the phone's own, built for touch and for transcripts of thousands of items.

A sent message starts a turn, steers the running one or is queued as a follow-up; the engine holds what the agent has not read yet, and the user can change it until the engine hands it to the agent. Messages an outdated engine refused are held in the browser, in a store shared per thread; once sending a held message has failed, newer messages are held behind it until it goes out. Stop puts waiting messages back into the draft, their images included. The thread's short-lived notices, such as why a queued follow-up could not start, stand above the message field. The transcript alone redraws as text streams in; the parts around it follow single fields of the thread, such as status, model, connection, notices, waiting messages and the open question.

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`ShownView.tsx`](thread/ShownView.tsx.md)                   | The full-screen view of what a phone session shows (`shown.tsx`): a widget, a file or the worktree's app preview. |
| [`ThreadChanges.tsx`](thread/ThreadChanges.tsx.md)           | The Changes view of a phone thread: the state of its workspace, the actions the factory accepts now (the desktop's… |
| [`ThreadConversation.tsx`](thread/ThreadConversation.tsx.md) | An agent's conversation on the phone: live transcript, its notices and questions, message field and model choice. |
| [`ThreadFactory.tsx`](thread/ThreadFactory.tsx.md)           | The Factory view of a phone thread: the waves its agent started as their supervisor, and the agents at work for it. |
| [`ThreadModelPicker.tsx`](thread/ThreadModelPicker.tsx.md)   | Lets the phone user choose the model an agent thread runs on, grouped by harness. |
| [`ThreadRequests.tsx`](thread/ThreadRequests.tsx.md)         | Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets. |
| [`ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)             | One agent thread on the phone (`/m/thread`): its chat, the changes of its worktree and the factory work it supervises… |
| [`TranscriptList.tsx`](thread/TranscriptList.tsx.md)         | The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items. |
| [`shown.tsx`](thread/shown.tsx.md)                           | Opening what a phone session shows (widgets, files, its app preview) above the chat, and the card that does it in the… |
| [`transcriptParts.tsx`](thread/transcriptParts.tsx.md)       | How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context. |
| [`transcriptRows.ts`](thread/transcriptRows.ts.md)           | Turns a transcript's items into the phone's rows: runs of tool calls and thoughts become one row of steps. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/editor/diff/`](../editor/diff.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/files/`](files.md)
- [`src/frontend/features/mobile/review/`](review.md)
- [`src/frontend/features/mobile/sessions/`](sessions.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/thread/`](../../app/m/thread.md)
- [`src/frontend/features/mobile/chat/`](chat.md)
- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/new/`](new.md)
- [`src/frontend/features/mobile/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessage`](thread/transcriptParts.tsx.md#interface-AssistantMessage) | function | ×1 | ×2 | The agent's reply as markdown; `streaming` while it is still being written. | `src/frontend/features/mobile/thread/transcriptParts.tsx:66-72` |
| [`ReasoningBlock`](thread/transcriptParts.tsx.md#interface-ReasoningBlock) | function | ×1 | ×1 | Reasoning, folded to one "Thinking" row. | `src/frontend/features/mobile/thread/transcriptParts.tsx:105-111` |
| [`ThreadConversation`](thread/ThreadConversation.tsx.md#interface-ThreadConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:100-165` |
| [`ThreadModelPicker`](thread/ThreadModelPicker.tsx.md#interface-ThreadModelPicker) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:15-39` |
| [`ThreadScreen`](thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:42-96` |
| [`ToolCallRow`](thread/transcriptParts.tsx.md#interface-ToolCallRow) | function | ×1 | ×1 | One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made. | `src/frontend/features/mobile/thread/transcriptParts.tsx:170-185` |
| [`TranscriptItems`](thread/TranscriptList.tsx.md#interface-TranscriptItems) | function | ×1 | ×1 | The scrolling items themselves, also for a transcript that is only read (a factory agent's session). | `src/frontend/features/mobile/thread/TranscriptList.tsx:42-130` |
| [`UserMessage`](thread/transcriptParts.tsx.md#interface-UserMessage) | function | ×1 | ×2 | The user's message: a right-aligned bubble with its markdown, attached images and context labels. | `src/frontend/features/mobile/thread/transcriptParts.tsx:47-63` |

**`AssistantMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:66-72` · function · ×1 files · ×2 uses

```tsx
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean })
```

The agent's reply as markdown; `streaming` while it is still being written.

**`ReasoningBlock`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:105-111` · function · ×1 files · ×1 uses

```tsx
export function ReasoningBlock({ text }: { text: string })
```

Reasoning, folded to one "Thinking" row.

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:100-165` · function · ×1 files · ×1 uses

```tsx
export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps)
```

**`ThreadModelPicker`** · `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:15-39` · function · ×1 files · ×1 uses

```tsx
export function ThreadModelPicker({ current, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void })
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:42-96` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`ToolCallRow`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:170-185` · function · ×1 files · ×1 uses

```tsx
export function ToolCallRow({ name, input, output, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps)
```

One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made.

**`TranscriptItems`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:42-130` · function · ×1 files · ×1 uses

```tsx
export function TranscriptItems({ items, streaming, isRunning }: TranscriptItemsProps)
```

The scrolling items themselves, also for a transcript that is only read (a factory agent's session).

**`UserMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:47-63` · function · ×1 files · ×2 uses

```tsx
export function UserMessage({ text, images = [], contextLabels = [] }: { text: string; images?: readonly ThreadImage[]; contextLabels?: readonly string[] })
```

The user's message: a right-aligned bubble with its markdown, attached images and context labels.
