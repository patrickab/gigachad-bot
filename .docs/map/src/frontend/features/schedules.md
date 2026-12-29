# `src/frontend/features/schedules`

Shows the user's scheduled tasks for agents: an overview in the sidebar and a page to create or edit each.

A scheduled task says when an agent runs, where, and what it is told; the list also holds tasks that agents made. The app shell takes the view from `snapScheduleView.tsx`, which puts the overview of `ScheduledTasks.tsx` into the left sidebar and shows a task beside the tab, where `TaskForm.tsx` is the page that edits and saves it.

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`ScheduledTasks.tsx`](schedules/ScheduledTasks.tsx.md)     | Lists the user's scheduled agent tasks and shows one as a page with its recent runs. |
| [`TaskForm.tsx`](schedules/TaskForm.tsx.md)                 | The form of one scheduled task: when it runs, in which session or folder, and the agent's prompt. |
| [`snapScheduleView.tsx`](schedules/snapScheduleView.tsx.md) | Places scheduled tasks in the app: an overview in the left sidebar, each task as content beside the tab. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scheduleView`](schedules/snapScheduleView.tsx.md#interface-scheduleView) | constant | ×1 | ×1 |  | `src/frontend/features/schedules/snapScheduleView.tsx:32-40` |

**`scheduleView`** · `src/frontend/features/schedules/snapScheduleView.tsx:32-40` · constant · ×1 files · ×1 uses

```tsx
export const scheduleView
```
