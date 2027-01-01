# `src/frontend/features/factory/panel/NodeDetails.tsx`

What is known of the work on a plan, goal or task, in two parts for its page: where it stands, and the figures, links,…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NodeMore`](#interface-NodeMore) | function | ×1 | ×1 | `unloadedPart` stands for the agents and commits while the node's plan is not loaded. | `src/frontend/features/factory/panel/NodeDetails.tsx:59-69` |
| [`NodeState`](#interface-NodeState) | function | ×1 | ×1 | The node's state, how far it is, and what holds it up. | `src/frontend/features/factory/panel/NodeDetails.tsx:32-56` |

<a id="interface-NodeMore"></a>

**`NodeMore`** · `src/frontend/features/factory/panel/NodeDetails.tsx:59-69` · function · ×1 files · ×1 uses

```tsx
export function NodeMore({ work, node, factsById, nowMs, onSelect, unloadedPart }: NodeDetailsProps & { nowMs: number; unloadedPart: ReactNode }): ReactElement
```

`unloadedPart` stands for the agents and commits while the node's plan is not loaded.

<a id="interface-NodeState"></a>

**`NodeState`** · `src/frontend/features/factory/panel/NodeDetails.tsx:32-56` · function · ×1 files · ×1 uses

```tsx
export function NodeState({ work, node, factsById, onSelect }: NodeDetailsProps): ReactElement
```

The node's state, how far it is, and what holds it up.
