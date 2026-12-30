# `src/frontend/features/schedules/snapScheduleView.tsx`

Places scheduled tasks in the app: an overview in the left sidebar, each task as content beside the tab.

Consumes:
- The overview and task page, loaded in the browser only when shown
- The shared view system for sidebar tools and content beside a tab

Provides:
- The scheduled-tasks sidebar tool, scoped to the settings menu
- A task opened from it as a `scheduled-task` view whose `path` is the task's id

Facts:
- The overview reads only while the tool is shown, a task page only while its content is shown
- Once a new task is created, its view moves on to the stored task's id

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](ScheduledTasks.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scheduleView`](#interface-scheduleView) | constant | ×1 | ×1 |  | `src/frontend/features/schedules/snapScheduleView.tsx:32-40` |

<a id="interface-scheduleView"></a>

**`scheduleView`** · `src/frontend/features/schedules/snapScheduleView.tsx:32-40` · constant · ×1 files · ×1 uses

```tsx
export const scheduleView
```
