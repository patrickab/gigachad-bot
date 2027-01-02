# `src/frontend/features/threads/noticeAction.ts`

What the button of a thread's live notice does: run a command of the thread, or open a page in a new browser tab.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runNoticeAction`](#interface-runNoticeAction) | function | ×2 | ×2 |  | `src/frontend/features/threads/noticeAction.ts:4-7` |

<a id="interface-runNoticeAction"></a>

**`runNoticeAction`** · `src/frontend/features/threads/noticeAction.ts:4-7` · function · ×2 files · ×2 uses

```ts
export function runNoticeAction(action: NoticeAction, runCommand: (name: string, args: string) => void): void
```
