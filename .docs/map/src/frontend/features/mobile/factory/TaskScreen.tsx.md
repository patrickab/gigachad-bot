# `src/frontend/features/mobile/factory/TaskScreen.tsx`

One factory task on the phone (`/m/task`): its session, brief, handoff and changes, with exactly the commands the core…

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](../../factory/taskBrief.ts.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](../../factory/useTaskDiff.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../../factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../factory/useTaskTimeline.ts.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../review/DiffView.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../thread/TranscriptList.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/task/page.tsx`](../../../app/m/task/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskScreen`](#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:38-104` |

<a id="interface-TaskScreen"></a>

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:38-104` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```
