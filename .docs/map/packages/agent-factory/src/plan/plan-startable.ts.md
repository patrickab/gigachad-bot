# `packages/agent-factory/src/plan/plan-startable.ts`

Checks whether an approved plan may start, and says why not before anything is created for it

Starting a plan creates branches and stores in one or more repositories, so each reason to refuse is checked first. The start itself and the judgement of where a plan stands both use these checks, so a plan shown as ready is one the start accepts.

Consumes:
- The brainstorm's plan, specification, idea and question records
- The branches and stores that exist in each repository the plan touches

Provides:
- The approved plan with its specifications, the open questions under their ideas and their links to missing records
- The refusal of a plan with a reserved name, no specification, open questions, missing links, titles that are no conventional commit titles, or specifications building on each other in a cycle
- The refusal of a plan whose store or branch name is taken in a repository

Invariants:
- Checks create nothing
- A repository is checked only while the plan's record does not name its store: what lies in a named one is the plan's own, also the branch a cut-off start left

Facts:
- `map` and `brainstorm` are reserved plan names
- A plan that is not approved gives null, not an error
- Only links between specifications of the same plan count for the cycle

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`approvedSpecifications`](#interface-approvedSpecifications) | function | ×2 | ×2 | The approved plan record `planName` and its specifications, highest priority first; null when it is not approved.… | `packages/agent-factory/src/plan/plan-startable.ts:31-51` |
| [`requireStartable`](#interface-requireStartable) | function | ×2 | ×2 | Throws unless the approved plan may start: every refusal is checked before anything is created. | `packages/agent-factory/src/plan/plan-startable.ts:84-105` |
| [`storeOf`](#interface-storeOf) | constant | ×2 | ×12 | The name of the plan store of `planName` in `repo`. | `packages/agent-factory/src/plan/plan-startable.ts:75` |
| [`ApprovedPlan`](#interface-ApprovedPlan) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-startable.ts:25` |
| [`ApprovedSpecification`](#interface-ApprovedSpecification) | type | ×1 | ×24 | One specification as approval sees it, with the ids of the plan's specifications it builds on and the supervisor's… | `packages/agent-factory/src/plan/plan-startable.ts:24` |

<a id="interface-approvedSpecifications"></a>

**`approvedSpecifications`** · `packages/agent-factory/src/plan/plan-startable.ts:31-51` · function · ×2 files · ×2 uses

```ts
export async function approvedSpecifications(brainstorm: Brainstorm, planName: string): Promise<ApprovedPlan | null>
```

The approved plan record `planName` and its specifications, highest priority first; null when it is not approved.
`openQuestions`: open questions under the specifications' ideas; `missingLinks`: their links to no live record.

<a id="interface-requireStartable"></a>

**`requireStartable`** · `packages/agent-factory/src/plan/plan-startable.ts:84-105` · function · ×2 files · ×2 uses

```ts
export async function requireStartable(planName: string, approved: ApprovedPlan): Promise<void>
```

Throws unless the approved plan may start: every refusal is checked before anything is created.

<a id="interface-storeOf"></a>

**`storeOf`** · `packages/agent-factory/src/plan/plan-startable.ts:75` · constant · ×2 files · ×12 uses

```ts
export const storeOf
```

The name of the plan store of `planName` in `repo`.

<a id="interface-ApprovedPlan"></a>

**`ApprovedPlan`** · `packages/agent-factory/src/plan/plan-startable.ts:25` · type · ×1 files · ×1 uses

```ts
export type ApprovedPlan
```

<a id="interface-ApprovedSpecification"></a>

**`ApprovedSpecification`** · `packages/agent-factory/src/plan/plan-startable.ts:24` · type · ×1 files · ×24 uses

```ts
export type ApprovedSpecification
```

One specification as approval sees it, with the ids of the plan's specifications it builds on and the supervisor's estimate.
