# `src/frontend/features/factory/AgentWindow.tsx`

Floating window that shows one factory agent: its overview, and on request its session transcripts

Lets a user look into any factory agent (coder, documenter, orchestrator, reviewer, architect or scout) from wherever its handle `<role>:<id>` appears. Coders and documenters show their task's brief and messages; the other roles show a report built from the factory's answer about their wave, plan or scout.

Consumes:
- Agent handle `<role>:<id>`: the id is a task for coder and documenter, a wave for orchestrator and reviewer, a plan store for architect, a scout for scout
- Agent rows of the factory's wave answers, matched by handle, for session ids and whether the agent works now
- The shared factory read of `waves.list` for one wave or plan, refreshed once per load; `plans.get`, `waves.get` and `scouts.get` called directly
- The task's row and detail (`useOpenedTask`), the detail with its last message read again when the row moves
- The task's timeline

Provides:
- One window for every factory agent role, with an error text for a handle it does not know

Invariants:
- The window must be keyed by handle
- A task's repository comes with its row or detail: only then is that repository's list read, which keeps the row current

State:
- The shown task (`h` and `l` move through the wave's started tasks), the repository and wave of the first task, and the opened session live in the component

Facts:
- A wave task's session ids and its siblings come from one read of its wave, repeated when the task's revision changes and held meanwhile, so stepping with `h` and `l` does not wait for it
- Overviews of orchestrator, reviewer, architect and scout are loaded on showing, on a notice that names no topic, and on the slow fallback while the agent works; that repeat is what learns that the agent stopped and ends the fallback of an open session
- A failed repeat of an overview keeps the one shown, with the error above it
- `j` scrolls up and `k` scrolls down, the reverse of vim
- The key handler listens on the whole window and stands down while a text field has focus or a modifier is held
- A task outside a wave is not looked up in the agent rows: its detail's session id stands in
- A scout's row is found through whoever sent it (wave, plan, session or a wave's task); without a known sender it has no session button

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
| [`AgentWindow`](#interface-AgentWindow) | function | ×0 | ×0 | The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`. | `src/frontend/features/factory/AgentWindow.tsx:328-334` |

<a id="interface-AgentWindow"></a>

**`AgentWindow`** · `src/frontend/features/factory/AgentWindow.tsx:328-334` · function · ×0 files · ×0 uses

```tsx
export function AgentWindow({ handle, onClose }: { handle: string; onClose: () => void })
```

The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`.
