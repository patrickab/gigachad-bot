# `src/frontend/features/pi/session-page/SessionLog.tsx`

Shows what one session works on and did: running orchestrators, then reports, decisions and landings by day.

It is the view beside the chat that tells what a session got done. A switch shows the graph of the session's plans instead, for a session with a brainstorm.

Consumes:
- The session's reports and decisions from the backend
- The factory's `repos.landings` for the thread's session ids
- The thread's factory work (waves, brainstorm, their cost) and its usage cost

Provides:
- The log with its start date, number of landings, cost and a way to open the session

Invariants:
- Landings and usage rest 60 s between refreshes because each factory read starts a process on the host

Facts:
- The log is read every 10 s while shown
- A failed landings read still shows reports and decisions, with the error above them
- Factory subagents are not listed here

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/Spinner.tsx`](../../../components/ui/Spinner.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](../../factory/panel/usePlanPages.ts.md)
- [`src/frontend/features/factory/panel/waveTone.ts`](../../factory/panel/waveTone.ts.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../PiTopBar.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/News.tsx`](News.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](sessionLog.ts.md)
- [`src/frontend/features/pi/session-page/shownOverviews.ts`](shownOverviews.ts.md)
- [`src/frontend/features/pi/session-page/useSessionLandings.ts`](useSessionLandings.ts.md)
- [`src/frontend/features/pi/session-page/useSessionLog.ts`](useSessionLog.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../useThreadWork.ts.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](../../threads/SessionHistory.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](../factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](snapSessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLog`](#interface-SessionLog) | function | ×0 | ×0 |  | `src/frontend/features/pi/session-page/SessionLog.tsx:48-122` |

<a id="interface-SessionLog"></a>

**`SessionLog`** · `src/frontend/features/pi/session-page/SessionLog.tsx:48-122` · function · ×0 files · ×0 uses

```tsx
export function SessionLog({ threadId, isShown, viewSwitch: outerSwitch }: {
  threadId: string
  isShown: boolean
  /** Leads to the views of the page around the log, in place of the log's own graph. */
  viewSwitch?: ReactNode
})
```
