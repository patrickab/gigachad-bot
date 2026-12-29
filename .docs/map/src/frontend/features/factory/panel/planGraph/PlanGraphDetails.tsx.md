# `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`

Details of one plan, wave or task of the plan graph: state, blockers, progress, cost, links and agents

Consumes:
- The work graph, the facts per node and the plan graph model's state labels and relations
- From the caller: how to draw decisions and how to select another node

Provides:
- The node's details with links to related nodes and its agents
- The display names of the work kinds

Facts:
- Plan approvals are left out of the decisions: a plan is approved in its document
- The agents list shows only where an agent window can be opened
- Figures the facts do not give read "unknown"; lists show five rows and the rest on demand
- The caller keys it by node, or an expanded list carries over to another node

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/AgentLine.tsx`](../AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../agentWindow.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../decideInbox.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../FactoryItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KIND_LABELS`](#interface-KIND_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:19` |
| [`PlanGraphDetails`](#interface-PlanGraphDetails) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:40-76` |

<a id="interface-KIND_LABELS"></a>

**`KIND_LABELS`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const KIND_LABELS: Record<WorkKind, string>
```

<a id="interface-PlanGraphDetails"></a>

**`PlanGraphDetails`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:40-76` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({
  work, node, factsById, nowMs, onSelect, renderDecisions, hasTitle = true, unloadedPart = null,
}: PlanGraphDetailsProps): ReactElement
```
