# `src/frontend/features/pi/session-page/SessionLog.tsx`

Shows one session's history: its reports, answered decisions and landings by day, newest first.

It is the view beside the chat that tells what a session got done. A landing unfolds to its changelog entry and links to its wave's page.

Consumes:
- The session's reports and decisions from the backend
- The factory's `repos.landings` for the thread id and the harness session id
- The thread's usage cost and, for a supervisor, its waves' cost from `waves.list`

Provides:
- The log with its start date, number of landings and cost

Invariants:
- Factory reads rest 60 s between refreshes because each starts a factory process on the host

Facts:
- A failed landings read still shows reports and decisions, with the error above them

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
- [`src/frontend/features/pi/PiTopBar.tsx`](../PiTopBar.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](sessionLog.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../useThreadWork.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](snapSessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLog`](#interface-SessionLog) | function | ×0 | ×0 |  | `src/frontend/features/pi/session-page/SessionLog.tsx:42-97` |

<a id="interface-SessionLog"></a>

**`SessionLog`** · `src/frontend/features/pi/session-page/SessionLog.tsx:42-97` · function · ×0 files · ×0 uses

```tsx
export function SessionLog({ threadId, isShown }: { threadId: string; isShown: boolean })
```
