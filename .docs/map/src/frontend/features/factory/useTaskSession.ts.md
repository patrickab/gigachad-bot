# `src/frontend/features/factory/useTaskSession.ts`

Loads a factory agent's session as a read-only transcript and keeps it current while the agent works

Reads the agent's messages through the backend, for the desktop and phone task screens and the floating agent window, and words what they show in place of a transcript. Unchanged answers are dropped, so a read without news does not redraw the transcript.

Consumes:
- The backend's transcript of a factory session, read on after the last settled item
- The transcript growing only at its end with stable item ids, which the change check relies on
- Change notices of the session

Provides:
- A transcript that survives failed reads, with the error beside it
- No read for an empty session id; the first read follows once the id is known
- An owner that passes `isShown` false gets no read and no repeat, and one read when it turns true; the default is shown
- One wording for desktop and phone of what stands in for the transcript: loading, the failed first read's error, or that there are no messages so far

Invariants:
- Once known the session id stays the same: an owner that changes it to another session must remount, or the old transcript stays until the new read
- The change check must cover every way a transcript can change: a tool result fills an existing item, so answered calls are counted separately

State:
- The mark and items of the last read live in the reader, which is created per session id

Facts:
- A session of factory log entries alone (`harness` items of type `entry/*`) counts as one without messages, because no view draws them
- The wording for no messages has to hold for an agent that has just started and for a finished one
- The slow repeat runs only while the owner says that the agent runs

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](../../hooks/useFactoryNotices.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](TaskSession.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskSession`](#interface-useTaskSession) | function | ×3 | ×3 | The transcript of the session `sessionId`, null until the first read. | `src/frontend/features/factory/useTaskSession.ts:81-93` |
| [`sessionPlaceholder`](#interface-sessionPlaceholder) | function | ×2 | ×2 | What stands in the place of the transcript, null when there are messages to draw. | `src/frontend/features/factory/useTaskSession.ts:23-27` |
| [`TaskSessionRead`](#interface-TaskSessionRead) | interface | ×1 | ×1 | A session as last read: `transcript` is null until a read worked, `error` is "" unless the last read failed. | `src/frontend/features/factory/useTaskSession.ts:12-15` |

<a id="interface-useTaskSession"></a>

**`useTaskSession`** · `src/frontend/features/factory/useTaskSession.ts:81-93` · function · ×3 files · ×3 uses

```ts
export function useTaskSession(sessionId: string, running: boolean, isShown = true): TaskSessionRead
```

The transcript of the session `sessionId`, null until the first read.

- Read only while the owner shows it (`isShown`): at once when shown again, the transcript read last stays held meanwhile
- Read again on each news of the session, the last of an ended agent too, and on the slow fallback while `running`
- Nothing is read while the page is hidden or the app tab is not in front, and once when either returns
- `sessionId` is empty until the task is known, then read at once; once known it is fixed per mount: key the owner by task
- A failed read keeps the transcript and sets `error`, the next successful one clears it

<a id="interface-sessionPlaceholder"></a>

**`sessionPlaceholder`** · `src/frontend/features/factory/useTaskSession.ts:23-27` · function · ×2 files · ×2 uses

```ts
export function sessionPlaceholder({ transcript, error }: TaskSessionRead): string | null
```

What stands in the place of the transcript, null when there are messages to draw.

<a id="interface-TaskSessionRead"></a>

**`TaskSessionRead`** · `src/frontend/features/factory/useTaskSession.ts:12-15` · interface · ×1 files · ×1 uses

```ts
export interface TaskSessionRead
```

A session as last read: `transcript` is null until a read worked, `error` is "" unless the last read failed.
