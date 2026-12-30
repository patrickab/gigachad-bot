# `src/frontend/features/mobile/thread/ThreadConversation.tsx`

An agent's conversation on the phone: live transcript, notices and questions, message field and model choice

Used by the phone's thread page and by the chat sheet of a workbench document. The message field says whether a message starts a turn, steers the one in progress or is queued until the turn ends. For a session with its own git worktree it also shows when the session only reads the main checkout.

Consumes:
- The live thread state and actions shared with the desktop
- The thread's held follow-ups, through which each message is sent
- The thread's shared workspace state, only to know whether the session has a workspace

Provides:
- A `beforeSend` hook for the caller to rewrite a message, sent or held alike, whose `onSent` runs once the engine accepted it or it is held
- The thread's live notices above the message field, errors as alerts
- The read-only mark beside the model picker
- Marks `open_session` or `return_session`, `new_session`, `send` and whether an answer streams, for the performance records

Invariants:
- Thread state is read on each render and never copied, so a resumed thread redraws without loss or repetition
- It selects no streamed text: the transcript list alone re-renders per streamed delta
- The read-only mark follows the live summary, never the workspace's state

Facts:
- A notice stays only as long as the data layer holds it; its action is not offered on the phone
- A turn waiting for an answer counts as in progress: Stop shows and a message goes as steer or follow-up
- Stop puts queued and held messages back into the draft, their images as attached files
- A message with a file other than an image is refused
- `send` is cancelled when a turn fails or a message is held, `open_session` when the thread cannot be read

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/composerFiles.ts`](../composerFiles.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](ImageViewer.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](ThreadBriefing.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](ThreadModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](TranscriptList.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](transcriptParts.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](../../threads/PendingMessages.tsx.md)
- [`src/frontend/features/threads/skillText.ts`](../../threads/skillText.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../../threads/useThreadFollowUps.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../workbench/DocumentChatSheet.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadConversation`](#interface-ThreadConversation) | function | ×2 | ×2 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:149-222` |
| [`PreparedPrompt`](#interface-PreparedPrompt) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:31-35` |

<a id="interface-ThreadConversation"></a>

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:149-222` · function · ×2 files · ×2 uses

```tsx
export function ThreadConversation({ threadId, beforeSend }: ThreadConversationProps)
```

<a id="interface-PreparedPrompt"></a>

**`PreparedPrompt`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:31-35` · interface · ×0 files · ×0 uses

```tsx
export interface PreparedPrompt
```
