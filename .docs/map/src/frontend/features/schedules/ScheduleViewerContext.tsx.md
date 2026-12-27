# `src/frontend/features/schedules/ScheduleViewerContext.tsx`

?

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)
- [`src/frontend/features/schedules/ScheduleViewer.tsx`](ScheduleViewer.tsx.md)
- [`src/frontend/features/schedules/ScheduleWindow.tsx`](ScheduleWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useScheduleViewer`](#interface-useScheduleViewer) | function | ×2 | ×2 |  | `src/frontend/features/schedules/ScheduleViewerContext.tsx:17-19` |
| [`OPEN_TASK_KEY`](#interface-OPEN_TASK_KEY) | constant | ×1 | ×2 | `sessionStorage` key of the open window: the id of its open task, "" at the list, absent while closed. A reload… | `src/frontend/features/schedules/ScheduleViewerContext.tsx:8` |
| [`ScheduleViewerProvider`](#interface-ScheduleViewerProvider) | function | ×1 | ×2 | Owns whether the scheduled tasks' window is open. | `src/frontend/features/schedules/ScheduleViewerContext.tsx:22-33` |

<a id="interface-useScheduleViewer"></a>

**`useScheduleViewer`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:17-19` · function · ×2 files · ×2 uses

```tsx
export function useScheduleViewer(): ScheduleViewerContextState
```

<a id="interface-OPEN_TASK_KEY"></a>

**`OPEN_TASK_KEY`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:8` · constant · ×1 files · ×2 uses

```tsx
export const OPEN_TASK_KEY
```

`sessionStorage` key of the open window: the id of its open task, "" at the list, absent while closed. A reload restores it.

<a id="interface-ScheduleViewerProvider"></a>

**`ScheduleViewerProvider`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:22-33` · function · ×1 files · ×2 uses

```tsx
export function ScheduleViewerProvider({ children }: { children: ReactNode })
```

Owns whether the scheduled tasks' window is open.
