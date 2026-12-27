# `src/frontend/features/mobile/thread/ThreadConversation.tsx`

An agent's conversation on the phone: live transcript, its notices and questions, message field and model choice.

Used by the phone's thread page and by the chat sheet of a workbench document. The message field says whether a message starts a turn, steers the one in progress or is queued in the engine until the turn ends. For a session with its own git worktree it also shows whether the session works there or only reads the main checkout.

Consumes:
- The live thread state and actions shared with the desktop, resumed by the data layer after sleep or network changes
- The thread's held follow-ups, through which every message is sent
- The thread's shared workspace state, only to know whether the session has a workspace

Provides:
- Hooks for the caller to rewrite a message before it is sent and to learn that it went out or was held
- The thread's live notices (e.g. why a queued follow-up could not start) above the message field, errors as alerts
- The session's place beside the model picker, nothing for a session without a workspace
- Marks `open_session` or `return_session`, `new_session`, `send` and whether an answer streams, for the performance records

Invariants:
- Thread state is read on every render and never copied, so a resumed thread redraws without loss or repetition
- It selects only status, model, connection, the loaded and empty flags, the read error, the notices and the read-only mark; the transcript list alone re-renders per streamed text
- The session's place follows the live summary's read-only mark, never the workspace's state

Facts:
- A notice stays only as long as the data layer holds it; it cannot be dismissed, and its action (command or link) is not offered on the phone
- A turn waiting for an answer (open dialog or secret request) counts as in progress: Stop shows and a message goes as steer or follow-up, since the engine refuses a prompt
- Stop puts queued and held messages back into the draft, their images as attached files; the engine's messages come before the held ones
- A message with a file other than an image is refused: an agent takes images only
- `send` is cancelled when a turn fails or a message is held, `open_session` when the thread cannot be read

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/composerFiles.ts`](../composerFiles.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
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
| [`ThreadConversation`](#interface-ThreadConversation) | function | ×2 | ×2 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:159-232` |

<a id="interface-ThreadConversation"></a>

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:159-232` · function · ×2 files · ×2 uses

```tsx
export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps)
```
