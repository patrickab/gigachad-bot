# `src/frontend/features/factory/TaskTimeline.tsx`

A task's pipeline, compact: totals, then each round's trigger, messages, gates, review and merge.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](../conversation/tools/format.ts.md)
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
