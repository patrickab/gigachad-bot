# `src/frontend/features/schedules/ScheduleWindow.tsx`

The Scheduled tasks window (sidebar's clock button): every task of the user, also those agents made, and the open task…

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/PageChrome.tsx`](../../components/ui/PageChrome.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/schedules/ScheduleViewerContext.tsx`](ScheduleViewerContext.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](TaskForm.tsx.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/schedules.ts`](../../lib/domain/schedules.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/schedules/ScheduleViewer.tsx`](ScheduleViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScheduleWindow`](#interface-ScheduleWindow) | function | ×0 | ×0 |  | `src/frontend/features/schedules/ScheduleWindow.tsx:35-92` |

<a id="interface-ScheduleWindow"></a>

**`ScheduleWindow`** · `src/frontend/features/schedules/ScheduleWindow.tsx:35-92` · function · ×0 files · ×0 uses

```tsx
export function ScheduleWindow({ onOpenItem, onClose }: { onOpenItem: (item: WorkspaceItem) => void; onClose: () => void })
```
