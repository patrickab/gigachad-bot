# `src/frontend/features/factory/TaskHandoff.tsx`

Pane with a coder's closing message on its task and the list of files it changed

What a user can read about a task once no runner holds it: what the agent said last, then the changed files, each leading to the diff.

Consumes:
- The message text its owner passes, which the task screen takes from the factory's `lastMessage`
- The task's parsed diff files and what they are compared with

Provides:
- The closing message as markdown, the changed files with line totals, and the task's tokens and cost

Facts:
- The whole message is rendered; nothing splits out its handoff or open points
- Clicking a file opens the diff as a whole, not at that file

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskHandoff`](#interface-TaskHandoff) | function | ×1 | ×1 | `start` is what `files` are compared with: since the session start they also hold what was merged in from the target. | `src/frontend/features/factory/TaskHandoff.tsx:11-48` |

<a id="interface-TaskHandoff"></a>

**`TaskHandoff`** · `src/frontend/features/factory/TaskHandoff.tsx:11-48` · function · ×1 files · ×1 uses

```tsx
export function TaskHandoff({ task, text, files, start, onShowChanges }: {
  task: FactoryTask
  /** The detail's `lastMessage`; the timeline's last coder entry may be a commit message the coder was asked for. */
  text: string
  files: readonly BranchDiffFile[]
  start: DiffStart
  onShowChanges: () => void
})
```

`start` is what `files` are compared with: since the session start they also hold what was merged in from the target.
