# `src/frontend/features/mobile/thread`

One agent session on the phone: its live conversation, worktree changes, factory work and subagents.

The phone's thread page shows the session as one screen whose views are the chat, the changes, the factory work and the subagents, the last three for a session that has them; widgets, files and the app preview the session shows open above it, as does an image of the transcript in full screen. Parts serve other phone screens too: the chat sheet of a workbench document shows the conversation, the factory's task screen draws transcripts with the same list, and saved chats reuse the message, reasoning and tool call pieces. Thread state and actions, the list of waiting messages and what a typed command means are shared with the desktop; the transcript, the notices, the request cards and the message field are the phone's own, built for touch and for transcripts of thousands of items.

A sent message starts a turn, steers the running one or is queued as a follow-up; the engine holds what the agent has not read yet, and the user can change it until the engine hands it to the agent. Messages the engine could not take are held in the browser, in a store shared per thread (`src/frontend/features/threads/useThreadFollowUps.ts`), and newer ones wait behind them where they would overtake. `/compact` compacts the context, and `!` and `!!` run a shell command on the thread page, while the document chat sheet refuses them. Stop puts waiting messages back into the draft, their images included. The thread's open requests and short-lived notices, some with a button, stand above the message field. The transcript list reads the streamed items itself, apart from the parts around it, which follow single fields of the thread, such as status, model, connection and notices. The transcript first paints the newest rows that fill the screen and then draws the rows above them a few per frame (`TranscriptList.tsx`).

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`ImageViewer.tsx`](thread/ImageViewer.tsx.md)               | The phone's full-screen view of one session image: swiping walks the others, Back closes it. Its state lies above the… |
| [`ShownView.tsx`](thread/ShownView.tsx.md)                   | The phone's full-screen view of a widget, file or app preview that an agent session shows. |
| [`ThreadChanges.tsx`](thread/ThreadChanges.tsx.md)           | The phone view of an agent thread's worktree: its state, merge and review actions, preview and diff with comments. |
| [`ThreadConversation.tsx`](thread/ThreadConversation.tsx.md) | An agent's conversation on the phone: live transcript, notices and questions, message field and model choice |
| [`ThreadFactory.tsx`](thread/ThreadFactory.tsx.md)           | The phone thread view of the factory work a session supervises: its waves and the agents at work for it. |
| [`ThreadModelPicker.tsx`](thread/ThreadModelPicker.tsx.md)   | Lets the phone user choose the model an agent thread runs on, grouped by harness. |
| [`ThreadRequests.tsx`](thread/ThreadRequests.tsx.md)         | Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets. |
| [`ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)             | The phone screen of one agent thread, with its chat, worktree changes, factory work and subagents. |
| [`TranscriptList.tsx`](thread/TranscriptList.tsx.md)         | The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items |
| [`shown.tsx`](thread/shown.tsx.md)                           | Opens what a phone agent session shows (widget, file, app preview) above the chat, through the page address |
| [`transcriptParts.tsx`](thread/transcriptParts.tsx.md)       | How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context. |
| [`transcriptRows.ts`](thread/transcriptRows.ts.md)           | Groups a transcript's items into the phone's rows, one row of steps per run of tool calls and thoughts. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/editor/diff/`](../editor/diff.md)
- [`src/frontend/features/factory/`](../factory.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/files/`](files.md)
- [`src/frontend/features/mobile/review/`](review.md)
- [`src/frontend/features/mobile/sessions/`](sessions.md)
- [`src/frontend/features/sign-in/`](../sign-in.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/m/thread/`](../../app/m/thread.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/chat/`](chat.md)
- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/new/`](new.md)
- [`src/frontend/features/mobile/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessage`](thread/transcriptParts.tsx.md#interface-AssistantMessage) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:76-82` |
| [`ImageViewerProvider`](thread/ImageViewer.tsx.md#interface-ImageViewerProvider) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/ImageViewer.tsx:79-93` |
| [`ReasoningBlock`](thread/transcriptParts.tsx.md#interface-ReasoningBlock) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:113-119` |
| [`ThreadConversation`](thread/ThreadConversation.tsx.md#interface-ThreadConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:147-251` |
| [`ThreadModelPicker`](thread/ThreadModelPicker.tsx.md#interface-ThreadModelPicker) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:15-44` |
| [`ThreadScreen`](thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:57-130` |
| [`ToolCallRow`](thread/transcriptParts.tsx.md#interface-ToolCallRow) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:177-194` |
| [`TranscriptItems`](thread/TranscriptList.tsx.md#interface-TranscriptItems) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/TranscriptList.tsx:56-219` |
| [`UserMessage`](thread/transcriptParts.tsx.md#interface-UserMessage) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:45-74` |
| [`useDropLeftoverViewerEntry`](thread/ImageViewer.tsx.md#interface-useDropLeftoverViewerEntry) | function | ×1 | ×1 | A reload loses the view but keeps its entry, on which the first Back would seem to do nothing: drops it. | `src/frontend/features/mobile/thread/ImageViewer.tsx:70-77` |

**`AssistantMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:76-82` · function · ×1 files · ×2 uses

```tsx
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean })
```

**`ImageViewerProvider`** · `src/frontend/features/mobile/thread/ImageViewer.tsx:79-93` · function · ×1 files · ×2 uses

```tsx
export function ImageViewerProvider({ children }: { children: ReactNode })
```

**`ReasoningBlock`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:113-119` · function · ×1 files · ×1 uses

```tsx
export function ReasoningBlock({ text }: { text: string })
```

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:147-251` · function · ×1 files · ×1 uses

```tsx
export function ThreadConversation({ threadId, beforeSend, onShell }: ThreadConversationProps)
```

**`ThreadModelPicker`** · `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:15-44` · function · ×1 files · ×1 uses

```tsx
export function ThreadModelPicker({ current: stored, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void })
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:57-130` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`ToolCallRow`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:177-194` · function · ×1 files · ×1 uses

```tsx
export function ToolCallRow({ name, input, output, shortened, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps)
```

**`TranscriptItems`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:56-219` · function · ×1 files · ×1 uses

```tsx
export function TranscriptItems({ items, streaming, isRunning, onLoadEarlier }: TranscriptItemsProps)
```

**`UserMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:45-74` · function · ×1 files · ×2 uses

```tsx
export function UserMessage({ text, skill, images = [], contextLabels = [] }: {
  text: string
  /** The skill the message called. */
  skill?: SkillBlock
  images?: readonly ThreadImage[]
  contextLabels?: readonly string[]
})
```

**`useDropLeftoverViewerEntry`** · `src/frontend/features/mobile/thread/ImageViewer.tsx:70-77` · function · ×1 files · ×1 uses

```tsx
export function useDropLeftoverViewerEntry(): void
```

A reload loses the view but keeps its entry, on which the first Back would seem to do nothing: drops it.
