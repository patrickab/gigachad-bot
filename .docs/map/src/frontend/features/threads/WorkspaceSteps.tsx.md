# `src/frontend/features/threads/WorkspaceSteps.tsx`

Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone

Consumes:
- The steps built from the thread workspace
- A retry callback for a failed merge and an optional opener for the full run's fix task

Provides:
- One line per step; opening it shows findings, fix outcomes or gate details

State:
- Which steps the user toggled and which finding is pointed at

Facts:
- A failed step starts open, all others closed
- A finding shows the short problem and implication when written, else the start of its text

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
