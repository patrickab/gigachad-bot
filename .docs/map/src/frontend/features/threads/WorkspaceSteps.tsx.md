# `src/frontend/features/threads/WorkspaceSteps.tsx`

Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone

Consumes:
- The steps built from the thread workspace
- A retry callback for a failed merge and an optional opener for the full run's fix task

Provides:
- One line per step; opening it shows findings, the agent's answers to them, a failed review's reason or gate details
- Per finding why the reviewer kept it open, that it needs the user's decision, and what the user decided; the decision itself is told to the agent in the chat

State:
- Which steps the user toggled and the id of the finding pointed at

Facts:
- A failed step starts open, all others closed
- Findings are matched by id, so pointing at one highlights it, its fix and itself in other rounds
- A finding shows the short problem and implication when written, else its claim; a click adds its place and, beside a short version, the whole claim
- A round with a failure reason shows only that reason

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](useSupervisedWork.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/severities.ts`](../../lib/domain/severities.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceSteps`](#interface-WorkspaceSteps) | function | ×2 | ×2 |  | `src/frontend/features/threads/WorkspaceSteps.tsx:38-86` |

<a id="interface-WorkspaceSteps"></a>

**`WorkspaceSteps`** · `src/frontend/features/threads/WorkspaceSteps.tsx:38-86` · function · ×2 files · ×2 uses

```tsx
export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps)
```
