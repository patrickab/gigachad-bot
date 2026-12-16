# `src/frontend/features/pi/SubagentRoster.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SubagentRoster`](#interface-SubagentRoster) | function | ×1 | ×1 | Compact roster of a session's subagents pinned above the composer: one row per child (status icon, agent, task, current… | `src/frontend/features/pi/SubagentRoster.tsx:107-147` |
| [`useSubagentRoster`](#interface-useSubagentRoster) | function | ×1 | ×1 | The subagents of a Pi session as a roster state, from this connection's `subagent` tool runs and the `subagent-async`… | `src/frontend/features/pi/SubagentRoster.tsx:28-40` |

<a id="interface-SubagentRoster"></a>

**`SubagentRoster`** · `src/frontend/features/pi/SubagentRoster.tsx:107-147` · function · ×1 files · ×1 uses

```tsx
export function SubagentRoster({ rows, onDismiss, onClear, inspect }: {
  rows: SubagentRow[]
  onDismiss: (id: string) => void
  onClear: () => void
  inspect: (row: SubagentRow) => Promise<InspectReply>
})
```

Compact roster of a session's subagents pinned above the composer: one row per child (status icon, agent, task, current tool, tokens, cost, elapsed).

- Collapsible, shows only its summary line when closed. Renders nothing without children
- A row opens its task, transcript window and output: background children read through `inspect`, foreground ones show what their tool call reported
- A finished child's row dismisses on hover, the header clears every finished one

<a id="interface-useSubagentRoster"></a>

**`useSubagentRoster`** · `src/frontend/features/pi/SubagentRoster.tsx:28-40` · function · ×1 files · ×1 uses

```tsx
export function useSubagentRoster(runs: Record<string, ToolRun>, widgets: Record<string, string[]>, running: boolean)
```

The subagents of a Pi session as a roster state, from this connection's `subagent` tool runs and the `subagent-async` widget.

- Finished children stay until dismissed, or until the next run starts (`running` rising), which clears them
- A child that vanishes from the sources while active counts as finished
