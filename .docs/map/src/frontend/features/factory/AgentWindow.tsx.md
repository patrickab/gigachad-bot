# `src/frontend/features/factory/AgentWindow.tsx`

Floating window that shows one factory agent: its overview, and on request its session transcripts

Lets a user look into any factory agent (coder, documenter, orchestrator, reviewer, architect or scout) from wherever its handle `<role>:<id>` appears. Coders and documenters show their task's brief and messages; the other roles show a report built from the factory's answer about their wave, plan or scout.

Consumes:
- Agent handle `<role>:<id>`: the id is a task for coder and documenter, a wave for orchestrator and reviewer, a plan store for architect, a scout for scout
- Agent rows of the factory's wave answers, matched by handle, for session ids and whether the agent works now; a wave task's row is matched by task id, and whether it works comes from the task
- The shared factory read of `waves.list`, refreshed once per load; `plans.get` is called and parsed here. A failed or rejected answer becomes the shown error, but a failed read of a wave task's sessions only leaves its session buttons out
- The coder's last message from `tasks.get` for a task's brief, read again when the task moves

Provides:
- One window for coder, documenter, orchestrator, reviewer, architect and scout, with an error text for a handle it does not know

Invariants:
- The window must be keyed by handle
- A task's repository has to be resolved with `tasks.get` before its brief can show: the task and its wave siblings come from that repository's list

State:
- The shown task (`h` and `l` move through the wave's started tasks while the default wave list holds the wave) and the opened session live in the component

Facts:
- A wave task's session ids are read again with every growth of its output; until the answer the header shows no session buttons and an opened session stops polling
- `j` scrolls up and `k` scrolls down, the reverse of vim
- The key handler listens on the whole window and stands down while a text field has focus or a modifier is held
- Overviews of orchestrator, reviewer, architect and scout are read once per handle and do not refresh while open
- A task outside a wave is not looked up in the agent rows: its own session id stands in
- A scout's row is found through whoever sent it (wave, plan, session or a wave's task); without a known sender, or sent by a task outside a wave, it has no session button

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](TaskSession.tsx.md)
- [`src/frontend/features/factory/factoryDetail.ts`](factoryDetail.ts.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](taskBrief.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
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
| [`AgentWindow`](#interface-AgentWindow) | function | ×0 | ×0 | The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`. | `src/frontend/features/factory/AgentWindow.tsx:326-332` |

<a id="interface-AgentWindow"></a>

**`AgentWindow`** · `src/frontend/features/factory/AgentWindow.tsx:326-332` · function · ×0 files · ×0 uses

```tsx
export function AgentWindow({ handle, onClose }: { handle: string; onClose: () => void })
```

The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`.
