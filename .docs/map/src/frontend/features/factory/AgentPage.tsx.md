# `src/frontend/features/factory/AgentPage.tsx`

The page of one factory agent: its overview, and on request the transcript of one of its sessions

Consumes:
- The agent's handle `<role>:<id>`
- The factory's answers about waves, plans, scouts and tasks, depending on the role

Provides:
- An overview per role and a switch to each of the agent's sessions

Facts:
- A handle names no repository: for a coder or documenter the task read by id does, and only then can the repository's list keep the row current
- No notice tells that an agent was killed: only the slow fallback read of an orchestrator or reviewer page finds it, which also ends the repeated reads of its open session
- A scout's page has no notice topics and relies on the fallback read

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](TaskSession.tsx.md)
- [`src/frontend/features/factory/factoryDetail.ts`](factoryDetail.ts.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](taskBrief.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](../../hooks/useFactoryNotices.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/LazyFactory.ts`](LazyFactory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentPage`](#interface-AgentPage) | function | ×0 | ×0 | The agent `handle` beside a tab or in a window. Without a key: its wave stays read while h and l step through the tasks. | `src/frontend/features/factory/AgentPage.tsx:345-347` |

<a id="interface-AgentPage"></a>

**`AgentPage`** · `src/frontend/features/factory/AgentPage.tsx:345-347` · function · ×0 files · ×0 uses

```tsx
export function AgentPage({ handle, onOpenAgent }: AgentPageProps)
```

The agent `handle` beside a tab or in a window. Without a key: its wave stays read while h and l step through the tasks.
