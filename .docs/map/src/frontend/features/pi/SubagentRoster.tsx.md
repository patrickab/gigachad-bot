# `src/frontend/features/pi/SubagentRoster.tsx`

List of a thread's subagents above the composer: what each is doing, its cost and time, and its output on demand.

Lets the user follow the child agents a thread started without searching the transcript. Finished children stay listed until dismissed or until the thread's next run starts.

Consumes:
- The current subagent rows, collected from the thread by the caller
- An inspect call that reads the task and messages of a background child or of a child with a thread of its own, for a background child also its output

Provides:
- The roster list, which renders nothing without children
- The roster state: rows merged over time, dismissing one and clearing all finished ones

Invariants:
- The caller must pass the same rows array while nothing changed: a new array on every render merges and sets state on every render

State:
- Rows and dismissals live in the roster hook, in memory only

Facts:
- The roster state is adjusted during render, not in an effect
- A child that vanishes from its sources while active counts as finished
- An open row's output is read when opened and again only when the child's status changes; it does not stream
- Rows the caller does not accept for inspection show only the task and output they carry; by default those are the rows without an inspect target, the Pi tab also accepts children with a thread of their own

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadRoster.tsx`](useThreadRoster.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SubagentRoster`](#interface-SubagentRoster) | function | ×1 | ×1 | Compact roster of a thread's subagents pinned above the composer: one row per child (status icon, agent, task, current… | `src/frontend/features/pi/SubagentRoster.tsx:114-156` |
| [`useRoster`](#interface-useRoster) | function | ×1 | ×1 | A roster state over the current subagent rows (pass the same array while they are unchanged). | `src/frontend/features/pi/SubagentRoster.tsx:30-42` |

<a id="interface-SubagentRoster"></a>

**`SubagentRoster`** · `src/frontend/features/pi/SubagentRoster.tsx:114-156` · function · ×1 files · ×1 uses

```tsx
export function SubagentRoster({ rows, onDismiss, onClear, inspect, canInspect = hasInspectTarget }: {
  rows: SubagentRow[]
  onDismiss: (id: string) => void
  onClear: () => void
  inspect: (row: SubagentRow) => Promise<InspectReply>
  canInspect?: (row: SubagentRow) => boolean
})
```

Compact roster of a thread's subagents pinned above the composer: one row per child (status icon, agent, task, current tool, tokens, cost, elapsed).

- Collapsible, shows only its summary line when closed. Renders nothing without children
- A row opens its task, transcript window and output: rows `canInspect` accepts (default: background children) read through
  `inspect`, the others show what their tool call reported
- A finished child's row dismisses on hover, the header clears every finished one

<a id="interface-useRoster"></a>

**`useRoster`** · `src/frontend/features/pi/SubagentRoster.tsx:30-42` · function · ×1 files · ×1 uses

```tsx
export function useRoster(current: SubagentRow[], running: boolean)
```

A roster state over the current subagent rows (pass the same array while they are unchanged).

- Finished children stay until dismissed, or until the next run starts (`running` rising), which clears them
- A child that vanishes from the sources while active counts as finished
