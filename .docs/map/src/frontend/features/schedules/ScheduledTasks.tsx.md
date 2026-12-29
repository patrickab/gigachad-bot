# `src/frontend/features/schedules/ScheduledTasks.tsx`

Lists the user's scheduled agent tasks and shows one as a page with its recent runs.

A scheduled task is a prompt that an agent runs at set times. The overview groups tasks into active, paused and finished and offers running, pausing and deleting them; a task's page wraps the edit form with an on/off switch and the runs, each opening its agent thread.

Consumes:
- The backend's scheduled-task calls; the list and a task's runs are polled every 4 s while shown, as nothing announces changes
- The task edit form, and its stored unsaved edits, which a deletion drops
- The thread of a run, opened as an item beside the view

Provides:
- The overview, which reports the task to open, or a new one, to its host
- The task page, which calls `onCreated` for a new task only while the page is still mounted

Invariants:
- A change made here goes through the shared change counter, so overview and open task page read again at once

State:
- A module-wide counter of successful changes

Facts:
- A task counts as finished when it is disabled and its single run time has passed; it gets no resume action or switch
- Run now is disabled while the last run has no finish time
- A failed read and a refused change are held apart: a good read does not clear why a change was refused
- In the list, a change in progress blocks only its own row

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/components/ui/EditorPage.tsx`](../../components/ui/EditorPage.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/Spinner.tsx`](../../components/ui/Spinner.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](TaskForm.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useBusyCount.ts`](../../hooks/useBusyCount.ts.md)
- [`src/frontend/hooks/useIsMounted.ts`](../../hooks/useIsMounted.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../hooks/useRefreshed.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/schedules.ts`](../../lib/domain/schedules.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/schedules/snapScheduleView.tsx`](snapScheduleView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScheduledTaskPage`](#interface-ScheduledTaskPage) | function | ×0 | ×0 | Task `taskId` as a page to edit, or an empty one for `NEW_TASK`; `onCreated` is not called once the page was left. | `src/frontend/features/schedules/ScheduledTasks.tsx:75-102` |
| [`ScheduledTasks`](#interface-ScheduledTasks) | function | ×0 | ×0 |  | `src/frontend/features/schedules/ScheduledTasks.tsx:59-72` |

<a id="interface-ScheduledTaskPage"></a>

**`ScheduledTaskPage`** · `src/frontend/features/schedules/ScheduledTasks.tsx:75-102` · function · ×0 files · ×0 uses

```tsx
export function ScheduledTaskPage({ taskId, isShown, onCreated }: { taskId: string; isShown: boolean; onCreated: (task: ScheduledTask) => void })
```

Task `taskId` as a page to edit, or an empty one for `NEW_TASK`; `onCreated` is not called once the page was left.

<a id="interface-ScheduledTasks"></a>

**`ScheduledTasks`** · `src/frontend/features/schedules/ScheduledTasks.tsx:59-72` · function · ×0 files · ×0 uses

```tsx
export function ScheduledTasks({ isShown, shownId, onOpen }: { isShown: boolean; shownId: string | null; onOpen: (taskId: string, title: string) => void })
```
