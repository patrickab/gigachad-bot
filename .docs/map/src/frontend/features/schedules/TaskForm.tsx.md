# `src/frontend/features/schedules/TaskForm.tsx`

One scheduled task as a page to edit: when it runs, where, and what the agent is told. Save shows once something…

## Directory

- [`src/frontend/features/schedules/`](../schedules.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/EditorPage.tsx`](../../components/ui/EditorPage.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../hooks/usePreviewModels.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/schedules.ts`](../../lib/domain/schedules.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/schedules/ScheduledTasks.tsx`](ScheduledTasks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskForm`](#interface-TaskForm) | function | ×1 | ×2 |  | `src/frontend/features/schedules/TaskForm.tsx:129-216` |
| [`dropEdits`](#interface-dropEdits) | constant | ×1 | ×1 | Forget the edits of a task, e.g. once it is deleted. | `src/frontend/features/schedules/TaskForm.tsx:70` |

<a id="interface-TaskForm"></a>

**`TaskForm`** · `src/frontend/features/schedules/TaskForm.tsx:129-216` · function · ×1 files · ×2 uses

```tsx
export function TaskForm({ task, onSave, state, notice, children }: {
  task?: ScheduledTask
  /** The stored task, null when it was refused. */
  onSave: (save: () => Promise<ScheduledTask>) => Promise<ScheduledTask | null>
  /** A property above the others. */
  state?: ReactNode
  notice?: ReactNode
  /** Below the prompt. */
  children?: ReactNode
})
```

<a id="interface-dropEdits"></a>

**`dropEdits`** · `src/frontend/features/schedules/TaskForm.tsx:70` · constant · ×1 files · ×1 uses

```tsx
export const dropEdits
```

Forget the edits of a task, e.g. once it is deleted.
