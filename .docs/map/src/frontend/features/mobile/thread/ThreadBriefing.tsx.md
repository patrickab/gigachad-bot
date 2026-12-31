# `src/frontend/features/mobile/thread/ThreadBriefing.tsx`

The session's briefing above the phone's message field: its bottom line, which unfolds to the news, the open decisions…

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../threads/DecisionCard.tsx.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](../../threads/SessionHistory.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](../../threads/decisionAnswers.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useRejections.ts`](../../threads/useRejections.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadBriefing`](#interface-ThreadBriefing) | function | ×1 | ×1 | Nothing for a thread that never reported. | `src/frontend/features/mobile/thread/ThreadBriefing.tsx:23-38` |

<a id="interface-ThreadBriefing"></a>

**`ThreadBriefing`** · `src/frontend/features/mobile/thread/ThreadBriefing.tsx:23-38` · function · ×1 files · ×1 uses

```tsx
export function ThreadBriefing({ threadId }: { threadId: string })
```

Nothing for a thread that never reported.
