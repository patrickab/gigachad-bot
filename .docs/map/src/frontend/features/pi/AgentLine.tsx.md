# `src/frontend/features/pi/AgentLine.tsx`

One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentLine`](#interface-AgentLine) | function | ×2 | ×2 |  | `src/frontend/features/pi/AgentLine.tsx:19-31` |

<a id="interface-AgentLine"></a>

**`AgentLine`** · `src/frontend/features/pi/AgentLine.tsx:19-31` · function · ×2 files · ×2 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```
