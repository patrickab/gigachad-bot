# `src/frontend/features/mobile/thread/ThreadRequests.tsx`

Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets.

Consumes:
- The open dialog carried by the thread's transcript
- Open secret requests, which come from gigachad itself rather than from the transcript

Provides:
- Answers in the same shapes the desktop sends: a value, a confirmation or a cancellation
- The error of a failed read of the secret requests, above the requests read before

Invariants:
- A secret's value is never shown back, and its input is cleared once the answer was sent

Facts:
- "No" on a confirmation answers false, which differs from cancelling the dialog
- A secret can be answered with a reference into a password manager instead of the value

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/PasskeyApproval.tsx`](../../threads/PasskeyApproval.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../threads/useThreadSecrets.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadRequests`](#interface-ThreadRequests) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadRequests.tsx:130-159` |

<a id="interface-ThreadRequests"></a>

**`ThreadRequests`** · `src/frontend/features/mobile/thread/ThreadRequests.tsx:130-159` · function · ×1 files · ×1 uses

```tsx
export function ThreadRequests({ threadId }: { threadId: string })
```
