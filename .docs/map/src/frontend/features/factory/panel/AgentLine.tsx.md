# `src/frontend/features/factory/panel/AgentLine.tsx`

One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent on click

Consumes:
- Agent role and tier values as the agent factory's answers define them; they are drawn unchanged

Provides:
- A purely presentational agent row; the caller decides what opening it does
- The two control sizes, dense for lists and press for targets outside them

Invariants:
- An unknown (null) cost goes through the shared cost formatter and does not show as 0

Facts:
- The control size classes defined here are also used by `AnswerField` in `BrainstormCards.tsx` and by `DecideInbox.tsx`

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentLine`](#interface-AgentLine) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/AgentLine.tsx:19-31` |

<a id="interface-AgentLine"></a>

**`AgentLine`** · `src/frontend/features/factory/panel/AgentLine.tsx:19-31` · function · ×3 files · ×3 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```
