# `packages/agent-factory/src/actions/actions-graph.ts`

Agent actions that read and rearrange which goals of a repository's open plans wait for each other

A goal is one specification of a plan; a link says it needs another goal's result. The actions show the graph of all open plans, one goal or one of its contracts, and change links or move goals between plans in one batch.

Consumes:
- The graph reads and the batch change of the plan domain
- The caller's identity and brainstorm repository from `calling-agent.ts`
- Contracts of the wave domain, read for a goal

Provides:
- `graph.get`: open plans with their goals, waves and links, and a revision
- `graph.goal`: a goal's specification, links and contract names, or one contract in full
- `graph.apply`: a batch of link, unlink and move changes on a revision, all or nothing, with agent cards for all three

Invariants:
- The author of a change comes from the caller's agent values or session, never from a parameter
- `repo` is optional without a filled-in default: a default from the caller's folder would refuse an agent whose folder is of another repository

Facts:
- The change item is one flat object for all ops, since agents fill that more reliably than a union; the fields per op are checked in the run and every fault is named
- The goal text comes from `specificationMarkdown`, not `planSpecificationOf`, which throws for a repository that is gone

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](calling-agent.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](../plan/graph-apply.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GRAPH`](#interface-GRAPH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-graph.ts:123-190` |

<a id="interface-GRAPH"></a>

**`GRAPH`** · `packages/agent-factory/src/actions/actions-graph.ts:123-190` · constant · ×0 files · ×0 uses

```ts
export const GRAPH
```
