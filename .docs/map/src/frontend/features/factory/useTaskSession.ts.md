# `src/frontend/features/factory/useTaskSession.ts`

A factory agent's session as a read-only transcript. Consumes `GET /api/threads/legacy/<id>/items`…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskSession`](#interface-useTaskSession) | function | ×2 | ×2 | The transcript of the session `sessionId`, null until the first read. | `src/frontend/features/factory/useTaskSession.ts:64-74` |

<a id="interface-useTaskSession"></a>

**`useTaskSession`** · `src/frontend/features/factory/useTaskSession.ts:64-74` · function · ×2 files · ×2 uses

```ts
export function useTaskSession(sessionId: string, revision: string, running: boolean): { transcript: Transcript | null; error: string }
```

The transcript of the session `sessionId`, null until the first read.

- Read again whenever `revision` changes, so the read when a task stops still lands, and every `TIMELINE_POLL_MS` while `running`
- The poll pauses while the page is hidden or the app tab is not in front, and reads once when either returns
- `sessionId` is fixed per mount: key the owner by task
- A failed read keeps the transcript and sets `error`, the next successful one clears it
