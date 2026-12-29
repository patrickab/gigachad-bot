# `src/frontend/features/pi/WorktreeNote.tsx`

Composer note that a session works in the main checkout because its repository gives no worktrees.

Without the note a user would not know that the agent edits the main checkout. Pressing it opens the factory setup form for the repository.

Consumes:
- The thread's workspace state, the repository's branch listing with `no_worktree`, and the factory setup dialog

Provides:
- The note and the way to set worktrees up

State:
- Whether the setup was saved, only while mounted

Facts:
- It shows only for a thread known to have no workspace in a repository that reports `no_worktree`
- After saving it reads that worktrees come with the next session

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](../factory/panel/setup/FactorySetupDialog.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorktreeNote`](#interface-WorktreeNote) | function | ×1 | ×1 |  | `src/frontend/features/pi/WorktreeNote.tsx:12-28` |

<a id="interface-WorktreeNote"></a>

**`WorktreeNote`** · `src/frontend/features/pi/WorktreeNote.tsx:12-28` · function · ×1 files · ×1 uses

```tsx
export function WorktreeNote({ threadId, cwd }: { threadId: string; cwd: string | null })
```
