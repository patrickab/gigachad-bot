# `src/frontend/hooks/useNowMs.ts`

React hook that returns the current time and renews it at an interval so shown ages stay right

Provides:
- Relative times age without refetching their data, every minute by default

Facts:
- While inactive the time stands still, and it is first renewed one interval after becoming active again

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](../features/chat/toolRun.tsx.md)
- [`src/frontend/features/conversation/tools/RowFigures.tsx`](../features/conversation/tools/RowFigures.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](../features/factory/panel/DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](../features/factory/panel/planGraph/PlanGraph.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../features/mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../features/threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../features/threads/WorkspaceSteps.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useNowMs`](#interface-useNowMs) | function | ×22 | ×25 | Current time in ms, renewed every `intervalMs` while `active`. | `src/frontend/hooks/useNowMs.ts:7-15` |

<a id="interface-useNowMs"></a>

**`useNowMs`** · `src/frontend/hooks/useNowMs.ts:7-15` · function · ×22 files · ×25 uses

```ts
export function useNowMs(intervalMs = 60_000, active = true): number
```

Current time in ms, renewed every `intervalMs` while `active`.
