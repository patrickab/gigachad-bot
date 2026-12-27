# `src/frontend/features/schedules/ScheduleViewerContext.tsx`

?

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)
- [`src/frontend/features/schedules/ScheduleViewer.tsx`](ScheduleViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useScheduleViewer`](#interface-useScheduleViewer) | function | ×2 | ×2 |  | `src/frontend/features/schedules/ScheduleViewerContext.tsx:13-15` |
| [`ScheduleViewerProvider`](#interface-ScheduleViewerProvider) | function | ×1 | ×2 | Owns whether the scheduled tasks' window is open. | `src/frontend/features/schedules/ScheduleViewerContext.tsx:18-22` |

<a id="interface-useScheduleViewer"></a>

**`useScheduleViewer`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:13-15` · function · ×2 files · ×2 uses

```tsx
export function useScheduleViewer(): ScheduleViewerContextState
```

<a id="interface-ScheduleViewerProvider"></a>

**`ScheduleViewerProvider`** · `src/frontend/features/schedules/ScheduleViewerContext.tsx:18-22` · function · ×1 files · ×2 uses

```tsx
export function ScheduleViewerProvider({ children }: { children: ReactNode })
```

Owns whether the scheduled tasks' window is open.
