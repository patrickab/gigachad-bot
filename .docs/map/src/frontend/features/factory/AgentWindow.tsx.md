# `src/frontend/features/factory/AgentWindow.tsx`

A factory agent's floating window, opened by its handle `<role>:<id>` (contract agent-window): first the agent's…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](TaskSession.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/factory/taskBrief.ts`](taskBrief.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/features/pi/factoryDetail.ts`](../pi/factoryDetail.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/LazyFactory.ts`](LazyFactory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentWindow`](#interface-AgentWindow) | function | ×0 | ×0 | The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`. | `src/frontend/features/factory/AgentWindow.tsx:322-328` |

<a id="interface-AgentWindow"></a>

**`AgentWindow`** · `src/frontend/features/factory/AgentWindow.tsx:322-328` · function · ×0 files · ×0 uses

```tsx
export function AgentWindow({ handle, onClose }: { handle: string; onClose: () => void })
```

The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`.
