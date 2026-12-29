# `src/frontend/features/schedules/ScheduledTasks.tsx`

The user's scheduled tasks, also those agents made: an overview with a line per task, and one task as a page to edit…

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
