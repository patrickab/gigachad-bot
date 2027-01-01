# `src/frontend/features/mobile/thread/ThreadScreen.tsx`

The phone screen of one agent thread, with its chat, its worktree changes and its factory work.

Consumes:
- The thread's live state, the list of all sessions and the thread's workspace state
- The thread's configuration, read each time the session menu opens and after a sign-in there, for what does not work with its agent
- The shared sign-in control, shown at an issue that a sign-in settles

Provides:
- One screen with a title that switches to another recent session and a menu that names the session's agent and holds its actions
- Reports the surface `session` and starts `open_diff` on opening the Changes view and the session opening on a pick among recent sessions

Facts:
- The chat stays mounted under the other views, so its draft and place survive
- It reads the whole session list to find its own row and to list recent sessions
- Seeing the thread clears its unread mark
- The agent's name comes from the thread's summary, so it stays when the configuration read fails because the agent is gone
- A failed configuration read is shown only for a thread with an agent of its own: a thread without a record answers 404 too

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SessionDot.tsx`](../../../components/ui/SessionDot.tsx.md)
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
- [`src/frontend/features/pi/ThreadAgents.tsx`](../../pi/ThreadAgents.tsx.md)
- [`src/frontend/features/pi/ThreadSubagents.tsx`](../../pi/ThreadSubagents.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../../pi/useThreadWork.ts.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../../sign-in/SignInControl.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/thread/page.tsx`](../../../app/m/thread/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadScreen`](#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:54-126` |

<a id="interface-ThreadScreen"></a>

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:54-126` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```
