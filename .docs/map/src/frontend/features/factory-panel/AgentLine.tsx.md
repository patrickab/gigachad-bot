# `src/frontend/features/factory-panel/AgentLine.tsx`

One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window.

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentLine`](#interface-AgentLine) | function | ×3 | ×3 |  | `src/frontend/features/factory-panel/AgentLine.tsx:19-31` |

<a id="interface-AgentLine"></a>

**`AgentLine`** · `src/frontend/features/factory-panel/AgentLine.tsx:19-31` · function · ×3 files · ×3 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```
