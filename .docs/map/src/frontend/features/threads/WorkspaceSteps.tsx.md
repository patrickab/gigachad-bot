# `src/frontend/features/threads/WorkspaceSteps.tsx`

A workspace's way into its target as a chain of steps (./mergeSteps), for desktop and phone: one line per step, opened…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/WorkspaceProgress.tsx`](WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceSteps`](#interface-WorkspaceSteps) | function | ×2 | ×2 |  | `src/frontend/features/threads/WorkspaceSteps.tsx:35-78` |

<a id="interface-WorkspaceSteps"></a>

**`WorkspaceSteps`** · `src/frontend/features/threads/WorkspaceSteps.tsx:35-78` · function · ×2 files · ×2 uses

```tsx
export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps)
```
