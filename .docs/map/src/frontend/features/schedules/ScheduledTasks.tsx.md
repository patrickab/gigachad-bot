# `src/frontend/features/schedules/ScheduledTasks.tsx`

The user's scheduled tasks, also those agents made: the overview with a line per task (`ScheduledTasks`), and one task…

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/components/ui/EditorPage.tsx`](../../components/ui/EditorPage.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/PageChrome.tsx`](../../components/ui/PageChrome.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](TaskForm.tsx.md)
- [`src/frontend/hooks/useIsMounted.ts`](../../hooks/useIsMounted.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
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
| [`ScheduledTaskPage`](#interface-ScheduledTaskPage) | function | ×0 | ×0 | Task `taskId` as a page to edit, with its last runs, or an empty one for `NEW_TASK`; `onCreated` hears of the task made… | `src/frontend/features/schedules/ScheduledTasks.tsx:96-124` |
| [`ScheduledTasks`](#interface-ScheduledTasks) | function | ×0 | ×0 | Every task as an overview; `onOpen` shows one or the form for `NEW_TASK`, `shownId` is the one on screen beside it. | `src/frontend/features/schedules/ScheduledTasks.tsx:80-93` |

<a id="interface-ScheduledTaskPage"></a>

**`ScheduledTaskPage`** · `src/frontend/features/schedules/ScheduledTasks.tsx:96-124` · function · ×0 files · ×0 uses

```tsx
export function ScheduledTaskPage({ taskId, isShown, onCreated }: { taskId: string; isShown: boolean; onCreated: (task: ScheduledTask) => void })
```

Task `taskId` as a page to edit, with its last runs, or an empty one for `NEW_TASK`; `onCreated` hears of the task made from it, unless the page was left by then.

<a id="interface-ScheduledTasks"></a>

**`ScheduledTasks`** · `src/frontend/features/schedules/ScheduledTasks.tsx:80-93` · function · ×0 files · ×0 uses

```tsx
export function ScheduledTasks({ isShown, shownId, onOpen }: { isShown: boolean; shownId: string | null; onOpen: (taskId: string, title: string) => void })
```

Every task as an overview; `onOpen` shows one or the form for `NEW_TASK`, `shownId` is the one on screen beside it.
