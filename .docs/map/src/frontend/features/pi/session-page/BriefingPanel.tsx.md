# `src/frontend/features/pi/session-page/BriefingPanel.tsx`

What an unfolded briefing shows, looking like an answer of the chat: the newest report and the open decisions. A picked…

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/Spinner.tsx`](../../../components/ui/Spinner.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](../../conversation/composer/composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](../composerInput.ts.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](sessionLog.ts.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](snapSessionLog.tsx.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../threads/DecisionCard.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](../../threads/decisionAnswers.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionBriefing.tsx`](SessionBriefing.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BriefingPanel`](#interface-BriefingPanel) | function | ×0 | ×0 |  | `src/frontend/features/pi/session-page/BriefingPanel.tsx:41-73` |

<a id="interface-BriefingPanel"></a>

**`BriefingPanel`** · `src/frontend/features/pi/session-page/BriefingPanel.tsx:41-73` · function · ×0 files · ×0 uses

```tsx
export function BriefingPanel({ threadId, brainstormRef }: { threadId: string; brainstormRef: BrainstormRef })
```
