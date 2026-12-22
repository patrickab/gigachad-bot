# `packages/agent-factory/src/plan/plan-approval.ts`

The approval of a plan's specifications: `startApprovedPlan` (idempotent) gives an approved plan a store per…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](../pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startApprovedPlan`](#interface-startApprovedPlan) | function | ×4 | ×4 | Starts the approved plan `planName` of `brainstormRepo`'s brainstorm: its plan stores, the waves its specifications may… | `packages/agent-factory/src/plan/plan-approval.ts:409-433` |
| [`approvalPlanName`](#interface-approvalPlanName) | function | ×1 | ×1 | The plan name a written plan or specification item belongs to; undefined for any other record or a purge. | `packages/agent-factory/src/plan/plan-approval.ts:464-467` |
| [`performUserCall`](#interface-performUserCall) | function | ×1 | ×1 | `brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification. | `packages/agent-factory/src/plan/plan-approval.ts:487-515` |
| [`requireSpecificationEditable`](#interface-requireSpecificationEditable) | function | ×1 | ×1 | Throws `refused` when the specification `id` has a wave that takes no new goal any more (reviewing, merging, merged). | `packages/agent-factory/src/plan/plan-approval.ts:209-218` |

<a id="interface-startApprovedPlan"></a>

**`startApprovedPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:409-433` · function · ×4 files · ×4 uses

```ts
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<{ declared: string[]; updated: string[]; waiting: string[] }>
```

Starts the approved plan `planName` of `brainstormRepo`'s brainstorm: its plan stores, the waves its specifications
may have now, and their changed goals on the waves they have. Idempotent; `updated`: the tags of the waves whose goal
changed; `waiting`: the specifications still without a wave.

<a id="interface-approvalPlanName"></a>

**`approvalPlanName`** · `packages/agent-factory/src/plan/plan-approval.ts:464-467` · function · ×1 files · ×1 uses

```ts
export function approvalPlanName(record: string, item: Item | null): string | undefined
```

The plan name a written plan or specification item belongs to; undefined for any other record or a purge.

<a id="interface-performUserCall"></a>

**`performUserCall`** · `packages/agent-factory/src/plan/plan-approval.ts:487-515` · function · ×1 files · ×1 uses

```ts
export async function performUserCall(
  brainstorm: Brainstorm,
  record: BrainstormRecordName,
  call: UserBrainstormCall,
  context: { origin: string; env?: RunnerEnv },
): Promise<{ item: Item | null; started: Awaited<ReturnType<typeof startApprovedPlan>> | null }>
```

`brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification.
- `brainstorm` writes as the calling session `context.origin`: an add belongs to it, an edit adopts a record without owner
- An edit or purge of a record of another brainstorm session is refused before the write, except parking, unparking or
  purging an idea (`isIdeaHousekeeping`): the owner clears ideas from any session, and the idea keeps its session
- An edit of a specification whose wave takes no new goal is refused before the write
- A plan that fails to start after the write keeps the item written; the error says so

<a id="interface-requireSpecificationEditable"></a>

**`requireSpecificationEditable`** · `packages/agent-factory/src/plan/plan-approval.ts:209-218` · function · ×1 files · ×1 uses

```ts
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string): Promise<void>
```

Throws `refused` when the specification `id` has a wave that takes no new goal any more (reviewing, merging, merged).
