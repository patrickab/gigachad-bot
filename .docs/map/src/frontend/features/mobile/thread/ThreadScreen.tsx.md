# `src/frontend/features/mobile/thread/ThreadScreen.tsx`

The phone screen of one agent thread, with its chat, its worktree changes and its factory work.

Consumes:
- The thread's live state, the list of all sessions and the thread's workspace state

Provides:
- One screen with a title that switches to another recent session and a menu of session actions

Facts:
- The chat stays mounted under the other views, so its draft and place survive
- It reads the whole session list to find its own row and to list recent sessions
- Seeing the thread clears its unread mark

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/screenTrail.ts`](../screenTrail.ts.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](../sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/shown.tsx`](shown.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../../pi/useThreadWork.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/thread/page.tsx`](../../../app/m/thread/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadScreen`](#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:42-96` |

<a id="interface-ThreadScreen"></a>

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:42-96` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```
