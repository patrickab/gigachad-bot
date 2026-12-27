# `src/frontend/features/schedules/TaskForm.tsx`

The form of one scheduled task: when it runs, where, and what the agent is told.

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../hooks/usePreviewModels.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/schedules.ts`](../../lib/domain/schedules.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/schedules/ScheduleWindow.tsx`](ScheduleWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskForm`](#interface-TaskForm) | function | ×1 | ×1 |  | `src/frontend/features/schedules/TaskForm.tsx:42-117` |

<a id="interface-TaskForm"></a>

**`TaskForm`** · `src/frontend/features/schedules/TaskForm.tsx:42-117` · function · ×1 files · ×1 uses

```tsx
export function TaskForm({ task, onSave }: { task?: ScheduledTask; onSave: (save: () => Promise<unknown>) => Promise<void> })
```
