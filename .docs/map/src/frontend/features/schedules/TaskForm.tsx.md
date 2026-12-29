# `src/frontend/features/schedules/TaskForm.tsx`

The form of one scheduled task: when it runs, in which session or folder, and the agent's prompt.

Unsaved edits are kept outside the form, so they survive leaving the page, though not a reload. A task changed elsewhere is taken over silently when nothing was edited; over unsaved edits the form warns that saving replaces the change and offers to discard them.

Consumes:
- The stored task, as a new object with each poll; a serialisation of its content tells a real change
- Recent sessions, repositories and harness models, to offer what a run can continue or start in
- The preview model menu, so a preview shows the model that actually runs
- The backend's create and replace calls, run through the caller's `onSave`

Provides:
- The create-or-edit form, with room for the caller's extra state, notice and content
- A way to drop a task's unsaved edits, for when it is deleted

Invariants:
- After a save, the edits hold until the stored task moves on, as the list is read again only later
- What was typed while a save ran stays an unsaved edit
- The folder of new sessions is not preselected: a run works unattended in it

State:
- Unsaved edits by task id, a new task under one shared key, in a module-wide store

Facts:
- A task for new sessions is saved with folder and model; one that continues a session is saved with the thread alone
- Sessions offered are the unarchived among the first 40 threads of the list, plus the chosen one
- Button presses inside the prompt field are cancelled, else the markdown's own buttons submit the form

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
| [`TaskForm`](#interface-TaskForm) | function | ×1 | ×2 |  | `src/frontend/features/schedules/TaskForm.tsx:123-208` |
| [`dropEdits`](#interface-dropEdits) | constant | ×1 | ×1 |  | `src/frontend/features/schedules/TaskForm.tsx:66` |

<a id="interface-TaskForm"></a>

**`TaskForm`** · `src/frontend/features/schedules/TaskForm.tsx:123-208` · function · ×1 files · ×2 uses

```tsx
export function TaskForm({ task, onSave, state, notice, children }: {
  task?: ScheduledTask
  /** Answers the stored task, null when the save was refused. */
  onSave: (save: () => Promise<ScheduledTask>) => Promise<ScheduledTask | null>
  state?: ReactNode
  notice?: ReactNode
  children?: ReactNode
})
```

<a id="interface-dropEdits"></a>

**`dropEdits`** · `src/frontend/features/schedules/TaskForm.tsx:66` · constant · ×1 files · ×1 uses

```tsx
export const dropEdits
```
