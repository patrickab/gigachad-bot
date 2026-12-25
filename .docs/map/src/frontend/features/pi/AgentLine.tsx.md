# `src/frontend/features/pi/AgentLine.tsx`

One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent's window on click.

Consumes:
- Agent role and tier values as the agent factory's answers define them; they are drawn unchanged

Provides:
- A purely presentational agent row; the caller decides what opening it does

Invariants:
- An unknown (null) cost goes through the shared cost formatter and shows its unknown mark, never 0
- An unknown tier or token count is left out of the row

Facts:
- Token and cost formatting is shared with the agents table, so both show the same numbers alike

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentLine`](#interface-AgentLine) | function | ×3 | ×3 |  | `src/frontend/features/pi/AgentLine.tsx:19-31` |

<a id="interface-AgentLine"></a>

**`AgentLine`** · `src/frontend/features/pi/AgentLine.tsx:19-31` · function · ×3 files · ×3 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```
