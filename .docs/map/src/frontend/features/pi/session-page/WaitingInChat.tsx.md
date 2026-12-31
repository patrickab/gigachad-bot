# `src/frontend/features/pi/session-page/WaitingInChat.tsx`

What waits for the user at the end of a session's chat. A picked answer waits as a chip in the composer.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](../../conversation/composer/composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](../composerInput.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/NewsCard.tsx`](NewsCard.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](sessionLog.ts.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../threads/DecisionCard.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](../../threads/decisionAnswers.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useRejections.ts`](../../threads/useRejections.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaitingInChat`](#interface-WaitingInChat) | function | ×0 | ×0 | At the end of the chat, what waits for the user: the open decisions, and the news from while they were elsewhere. A… | `src/frontend/features/pi/session-page/WaitingInChat.tsx:36-42` |

<a id="interface-WaitingInChat"></a>

**`WaitingInChat`** · `src/frontend/features/pi/session-page/WaitingInChat.tsx:36-42` · function · ×0 files · ×0 uses

```tsx
export function WaitingInChat({ threadId, brainstormRef, sentCount }: { threadId: string; brainstormRef: BrainstormRef; sentCount: number })
```

At the end of the chat, what waits for the user: the open decisions, and the news from while they were elsewhere.
A message settles both, so `sentCount`, the messages that went out, has them read anew.
