# `agents/contracts/workflow-list.ts`

Defines how a scout hands over the list of a repository's workflows, from what triggers each to its result.

Consumes:
- The shared non-blank text shape

Provides:
- The `workflow_list` hand-over: at most 20 workflows, weightiest first, each with name, description and the files it runs through

Facts:
- Unique names and a path inside a limited scope are asked in descriptions, not enforced by the schema

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_WORKFLOWS`](#interface-MAX_WORKFLOWS) | constant | ×1 | ×0 |  | `agents/contracts/workflow-list.ts:6` |
| [`WORKFLOW_LIST`](#interface-WORKFLOW_LIST) | constant | ×1 | ×2 |  | `agents/contracts/workflow-list.ts:26-30` |
| [`WorkflowList`](#interface-WorkflowList) | type | ×1 | ×0 |  | `agents/contracts/workflow-list.ts:24` |

<a id="interface-MAX_WORKFLOWS"></a>

**`MAX_WORKFLOWS`** · `agents/contracts/workflow-list.ts:6` · constant · ×1 files · ×0 uses

```ts
export const MAX_WORKFLOWS
```

<a id="interface-WORKFLOW_LIST"></a>

**`WORKFLOW_LIST`** · `agents/contracts/workflow-list.ts:26-30` · constant · ×1 files · ×2 uses

```ts
export const WORKFLOW_LIST: AgentContract<WorkflowList>
```

<a id="interface-WorkflowList"></a>

**`WorkflowList`** · `agents/contracts/workflow-list.ts:24` · type · ×1 files · ×0 uses

```ts
export type WorkflowList
```
