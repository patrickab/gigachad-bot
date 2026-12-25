# `src/frontend/features/pi/useThreadTurnActions.ts`

Lets the user branch an agent thread at a past turn, or edit an earlier prompt and run it again.

These are the actions on a finished turn in the transcript. Forking opens a new thread in the tab's place; editing removes the prompt and everything after it from the same thread and sends the changed text.

Consumes:
- The thread's fork, remove-turn and send actions
- The harness capabilities `checkpoints` and `fileRestore`
- The image URLs the transcript shows, fetched again as the data an edit sends

Provides:
- Fork always, edit only with `checkpoints`
- Failures as errors worded for the user, which the thread view shows as its notice

Invariants:
- What is offered depends on capabilities, never on the harness's name
- A prompt's images are read before its turn is removed: the removal drops them
- File restore is requested only with `fileRestore`: the Pi engine rejects it
- A thread image's URL must answer the original bytes of its stated MIME type: an edit sends them to the model

Facts:
- Without `fileRestore` an edit rewinds the conversation but leaves the workspace files as they are
- If sending fails after the removal, the old turns are already gone
- A prompt without an engine turn (a legacy item, a UI part) cannot be edited

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadTurnActions`](#interface-useThreadTurnActions) | function | ×1 | ×1 | Fork and edit for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place. | `src/frontend/features/pi/useThreadTurnActions.ts:69-73` |

<a id="interface-useThreadTurnActions"></a>

**`useThreadTurnActions`** · `src/frontend/features/pi/useThreadTurnActions.ts:69-73` · function · ×1 files · ×1 uses

```ts
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions
```

Fork and edit for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place.
