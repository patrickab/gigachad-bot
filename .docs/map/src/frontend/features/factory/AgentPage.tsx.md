# `src/frontend/features/factory/AgentPage.tsx`

The page of one factory agent: its overview, and on request the transcript of one of its sessions

Consumes:
- The agent's handle `<role>:<id>`; coder, documenter, orchestrator, reviewer, architect and scout are understood, any other shows an error
- The factory's answers about tasks, waves, plans, scouts and their agent rows, depending on the role

Provides:
- An overview per role and a switch to each of the agent's sessions
- For a coder or documenter: j and k scroll, h and l step to the started tasks of the same wave through the caller's `onOpenAgent`

Invariants:
- The caller must not key the page by the handle: the wave's list stays read while the user steps through its tasks

Facts:
- A handle names no repository: for a coder or documenter the task read by id supplies it, and the repository's task list is read from then on
- A task in a wave takes its sessions from the wave's agent rows, one outside a wave from its own session
- No notice tells that an agent was killed: an orchestrator, reviewer, architect or scout page finds it by the fallback read, which runs while the agent is active or the last read failed
- A scout page subscribes to no notice topics, and a scout without report or error counts as active because a waiting scout has no active row
- The page takes the focus for its keys on each task, unless the user is typing in a text field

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
| [`AgentPage`](#interface-AgentPage) | function | ×0 | ×0 | The agent `handle`. Do not key it by the handle: its wave stays read while the user steps through the tasks. | `src/frontend/features/factory/AgentPage.tsx:306-308` |

<a id="interface-AgentPage"></a>

**`AgentPage`** · `src/frontend/features/factory/AgentPage.tsx:306-308` · function · ×0 files · ×0 uses

```tsx
export function AgentPage({ handle, onOpenAgent }: AgentPageProps)
```

The agent `handle`. Do not key it by the handle: its wave stays read while the user steps through the tasks.
