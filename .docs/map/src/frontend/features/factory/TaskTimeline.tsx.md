# `src/frontend/features/factory/TaskTimeline.tsx`

Compact history of a factory task by round: messages, checks, reviews, merge and total cost

Shows how a task got to where it is. A round is one pass of the coder followed by checks and possibly a review; each names what triggered it, and the details of failures stay folded away.

Consumes:
- The task's timeline entries in append order, grouped by round
- The factory's usage total for the task

Invariants:
- Every round trigger and gate phase needs a label here; the label records are keyed by their types, so a trigger the factory publishes without a label fails the type check

Facts:
- An earlier round still recorded as running shows no status: the next round ended it, and its trigger says how
- Within a round all messages are listed before all checks, not interleaved by time
- Consecutive coder messages count as one turn: the last shows, the earlier ones are folded away
- Only the current round's review findings start open
- The doc comment promises a merge request's branches, but the component draws none

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](ReviewStep.tsx.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPanel.tsx`](AgentPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskTimeline`](#interface-TaskTimeline) | function | ×1 | ×1 | A task's pipeline, compact: a merge request's branches, totals, then each round with its trigger, status, what the user… | `src/frontend/features/factory/TaskTimeline.tsx:198-228` |

<a id="interface-TaskTimeline"></a>

**`TaskTimeline`** · `src/frontend/features/factory/TaskTimeline.tsx:198-228` · function · ×1 files · ×1 uses

```tsx
export function TaskTimeline({ entries, usage, error }: {
  entries: readonly FactoryTimelineEntry[]
  usage: FactoryUsage | null
  error: string
})
```

A task's pipeline, compact: a merge request's branches, totals, then each round with its trigger, status, what the
user and the coder wrote, the coder's questions, gates, review, and merge.

- `entries` are the task's timeline in append order (`useTaskTimeline`), `usage` the core's total of the task
- Details stay behind disclosures: a failed command's output, a merge error, the findings of earlier rounds
