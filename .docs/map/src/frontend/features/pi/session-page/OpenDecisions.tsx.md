# `src/frontend/features/pi/session-page/OpenDecisions.tsx`

The open decisions of a session, on its overview and in its log. A picked answer waits as a chip in the session's…

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](../../conversation/composer/composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](../composerInput.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](sessionLog.ts.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../threads/DecisionCard.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](../../threads/decisionAnswers.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/useRejections.ts`](../../threads/useRejections.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenDecisions`](#interface-OpenDecisions) | function | ×2 | ×2 | What waits for the user's answer, nothing without any. | `src/frontend/features/pi/session-page/OpenDecisions.tsx:29-43` |

<a id="interface-OpenDecisions"></a>

**`OpenDecisions`** · `src/frontend/features/pi/session-page/OpenDecisions.tsx:29-43` · function · ×2 files · ×2 uses

```tsx
export function OpenDecisions({ threadId, brainstormRef, log, className }: { threadId: string; brainstormRef: BrainstormRef; log: SessionLog; className?: string })
```

What waits for the user's answer, nothing without any.
