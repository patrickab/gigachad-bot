# `src/frontend/features/pi/SubagentRoster.tsx`

The subagent roster above the Pi composer and its roster state (rows, dismissals, the clearing a new run does).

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
