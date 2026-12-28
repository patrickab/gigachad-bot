# `src/frontend/features/factory/useTaskSession.ts`

Loads a factory agent's session as a read-only transcript and keeps it current while the agent works

Reads the agent's messages through the backend, for the task screens and the agent's page, and words what shows in place of a transcript. Unchanged answers are dropped, so a read without news does not redraw the transcript.

Consumes:
- The backend's transcript of a factory session, read on after the items held
- The session file growing only at its end with stable item ids, which the change check relies on
- Change notices of the session

Provides:
- A transcript that survives failed reads, with the error beside it
- No read for an empty session id; the first read follows once the id is known
- A new session id starts without a transcript, and a late answer of the former session is dropped
- No read while the owner passes `isShown` false
- One wording of what stands in for the transcript: loading, the failed first read's error, or that there are no messages so far

Invariants:
- The change check must cover every way a transcript can change: item count, last id, answered tool calls and `complete` tell a new read from the last

State:
- The mark and items of the last read live in the reader, which is created per session id

Facts:
- A session of factory log entries alone (`harness` items of type `entry/*`) counts as one without messages, because no view draws them
- The slow repeat runs only while the owner says that the agent runs

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/hooks/useFactoryNotices.ts`](../../hooks/useFactoryNotices.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](AgentPage.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](TaskSession.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskSession`](#interface-useTaskSession) | function | ×3 | ×3 | The transcript of the session `sessionId`, empty while that is not known yet. | `src/frontend/features/factory/useTaskSession.ts:73-88` |
| [`sessionPlaceholder`](#interface-sessionPlaceholder) | function | ×2 | ×2 | What stands in the place of the transcript, null when there are messages to draw. | `src/frontend/features/factory/useTaskSession.ts:22-26` |
| [`TaskSessionRead`](#interface-TaskSessionRead) | interface | ×1 | ×1 | A session as last read: `transcript` is null until a read worked, `error` is "" unless the last read failed. | `src/frontend/features/factory/useTaskSession.ts:9-12` |

<a id="interface-useTaskSession"></a>

**`useTaskSession`** · `src/frontend/features/factory/useTaskSession.ts:73-88` · function · ×3 files · ×3 uses

```ts
export function useTaskSession(sessionId: string, running: boolean, isShown = true): TaskSessionRead
```

The transcript of the session `sessionId`, empty while that is not known yet.

- Read only while `isShown`, the page is visible and the app tab is in front: at once when that begins, then on each news of the session
- A new `sessionId` starts without a transcript, a failed read keeps the one held

<a id="interface-sessionPlaceholder"></a>

**`sessionPlaceholder`** · `src/frontend/features/factory/useTaskSession.ts:22-26` · function · ×2 files · ×2 uses

```ts
export function sessionPlaceholder({ transcript, error }: TaskSessionRead): string | null
```

What stands in the place of the transcript, null when there are messages to draw.

<a id="interface-TaskSessionRead"></a>

**`TaskSessionRead`** · `src/frontend/features/factory/useTaskSession.ts:9-12` · interface · ×1 files · ×1 uses

```ts
export interface TaskSessionRead
```

A session as last read: `transcript` is null until a read worked, `error` is "" unless the last read failed.
