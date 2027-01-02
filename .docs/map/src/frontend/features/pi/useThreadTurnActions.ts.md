# `src/frontend/features/pi/useThreadTurnActions.ts`

Lets the user go back to a past turn of an agent thread, or edit an earlier prompt and run it again.

These are the actions on a finished turn in the transcript. Going back removes the later turns from the same thread; editing removes the prompt and everything after it and sends the changed text with the prompt's images.

Consumes:
- The thread's remove-turn action and its follow-up queue, which sends the edited prompt
- The harness capabilities `checkpoints` and `fileRestore`
- The image URLs the transcript shows, fetched again as the data an edit sends

Provides:
- Removing later turns and editing a prompt, both only with `checkpoints`
- Failures as errors worded for the user, which the thread view shows as its notice
- `UnsentEditError` for an edit whose turns are removed but which was not sent: it carries the only copy of the message

Invariants:
- What is offered depends on capabilities, never on the harness's name
- A prompt's images are read before its turn is removed: the removal drops them
- File restore is requested only by an edit and only with `fileRestore`
- A thread image's URL must answer the original bytes of its stated MIME type: an edit sends them to the model

Facts:
- Going back never restores files, and without `fileRestore` neither does an edit
- An edit the engine cannot take yet is held like any message instead of failing
- If sending is refused for good after the removal, the old turns are already gone
- A prompt without an engine turn (a legacy item, a UI part) cannot be edited or removed

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../threads/useThreadFollowUps.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnsentEditError`](#interface-UnsentEditError) | class | ×1 | ×1 | An edit whose turns are removed but which was not sent: `unsent` is the only copy of it. | `src/frontend/features/pi/useThreadTurnActions.ts:25-29` |
| [`useThreadTurnActions`](#interface-useThreadTurnActions) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadTurnActions.ts:75-79` |

<a id="interface-UnsentEditError"></a>

**`UnsentEditError`** · `src/frontend/features/pi/useThreadTurnActions.ts:25-29` · class · ×1 files · ×1 uses

```ts
export class UnsentEditError extends Error
```

An edit whose turns are removed but which was not sent: `unsent` is the only copy of it.

<a id="interface-useThreadTurnActions"></a>

**`useThreadTurnActions`** · `src/frontend/features/pi/useThreadTurnActions.ts:75-79` · function · ×1 files · ×1 uses

```ts
export function useThreadTurnActions(threadId: string): ThreadTurnActions
```
