# `src/frontend/features/schedules`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                  | Description |
| --------------------------------------------------------------------- | --- |
| [`ScheduleViewer.tsx`](schedules/ScheduleViewer.tsx.md)               | ? |
| [`ScheduleViewerContext.tsx`](schedules/ScheduleViewerContext.tsx.md) | ? |
| [`ScheduleWindow.tsx`](schedules/ScheduleWindow.tsx.md)               | The Scheduled tasks window (sidebar's clock button): every task of the user, also those agents made, and the open task… |
| [`TaskForm.tsx`](schedules/TaskForm.tsx.md)                           | The form of one scheduled task: when it runs, where, and what the agent is told. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScheduleViewer`](schedules/ScheduleViewer.tsx.md#interface-ScheduleViewer) | function | ×1 | ×1 |  | `src/frontend/features/schedules/ScheduleViewer.tsx:10-13` |
| [`ScheduleViewerProvider`](schedules/ScheduleViewerContext.tsx.md#interface-ScheduleViewerProvider) | function | ×1 | ×2 | Owns whether the scheduled tasks' window is open. | `src/frontend/features/schedules/ScheduleViewerContext.tsx:22-33` |
| [`useScheduleViewer`](schedules/ScheduleViewerContext.tsx.md#interface-useScheduleViewer) | function | ×1 | ×1 |  | `src/frontend/features/schedules/ScheduleViewerContext.tsx:17-19` |

**`ScheduleViewer`** · `src/frontend/features/schedules/ScheduleViewer.tsx:10-13` · function · ×1 files · ×1 uses

```tsx
export function ScheduleViewer({ onOpenItem }: { onOpenItem: (item: WorkspaceItem) => void })
```

**`ScheduleViewerProvider`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:22-33` · function · ×1 files · ×2 uses

```tsx
export function ScheduleViewerProvider({ children }: { children: ReactNode })
```

Owns whether the scheduled tasks' window is open.

**`useScheduleViewer`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:17-19` · function · ×1 files · ×1 uses

```tsx
export function useScheduleViewer(): ScheduleViewerContextState
```
