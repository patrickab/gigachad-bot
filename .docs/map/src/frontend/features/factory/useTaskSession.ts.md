# `src/frontend/features/factory/useTaskSession.ts`

Loads a factory agent's session as a read-only transcript and keeps it current while the agent works

Reads the agent's saved session file through the backend, for the desktop and phone task screens and the floating agent window. Unchanged answers are dropped, so a poll without news does not redraw the transcript.

Consumes:
- The backend's transcript of a stored session file, read on after the last settled item
- The session file being append-only with stable item ids, which the change check relies on

Provides:
- A transcript that survives failed reads, with the error beside it
- No read for an empty session id; the first read follows once the id is known
- An owner that passes `isShown` false gets no read and no poll, and one read when it turns true; the default is shown

Invariants:
- Once known the session id stays the same: an owner that changes it to another session must remount, or the old transcript stays until the new read
- The change check must cover every way a transcript can change: a tool result fills an existing item, so answered calls are counted separately

State:
- The mark and items of the last read live in the reader, which is created per session id

Facts:
- The route reads one session file and no engine thread: the factory's own session file of a task run as an engine thread holds the task log of factory entries, not the coder's messages
- A read asked for while one is pending is dropped, not queued
- Polls every 2 s while the agent runs, and pauses while the page is hidden or the tab is not in front

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskSession`](#interface-useTaskSession) | function | ×3 | ×3 | The transcript of the session `sessionId`, null until the first read. | `src/frontend/features/factory/useTaskSession.ts:68-78` |

<a id="interface-useTaskSession"></a>

**`useTaskSession`** · `src/frontend/features/factory/useTaskSession.ts:68-78` · function · ×3 files · ×3 uses

```ts
export function useTaskSession(sessionId: string, revision: string, running: boolean, isShown = true): { transcript: Transcript | null; error: string }
```

The transcript of the session `sessionId`, null until the first read.

- Read only while the owner shows it (`isShown`): at once when shown again, the transcript read last stays held meanwhile
- Read again whenever `revision` changes, so the read when a task stops still lands, and every `TIMELINE_POLL_MS` while `running`
- The poll pauses while the page is hidden or the app tab is not in front, and reads once when either returns
- `sessionId` is empty until the task is known, then read at once; once known it is fixed per mount: key the owner by task
- A failed read keeps the transcript and sets `error`, the next successful one clears it
