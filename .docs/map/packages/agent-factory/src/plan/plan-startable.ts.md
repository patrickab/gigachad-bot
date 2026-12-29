# `packages/agent-factory/src/plan/plan-startable.ts`

Checks whether an approved plan may start, and says why not before anything is created for it

Starting a plan creates branches and stores in one or more repositories, so each reason to refuse is checked first. The start itself and the judgement of where a plan stands both use these checks, so a plan shown as ready is one the start accepts.

Consumes:
- The brainstorm's plan, specification, idea and question records
- The branches and stores that exist in each repository the plan touches

Provides:
- The approved plan with its specifications and their links, the open questions under their ideas and their origins that name missing records
- The refusal of a plan with a reserved name, no specification, open questions, missing links, titles that are no conventional commit titles, or specifications building on each other in a cycle
- The refusal of a plan whose store or branch name is taken in a repository
- The branch a plan's store starts from and lands on: the plan's stored target in the brainstorm's repository, else the branch checked out
- The refusal of a plan whose branch to land on does not exist or has no committed factory.yaml
- What each goal of a plan store waits for, and which of it keeps the goal's wave from being declared
- The dependency commits of a new wave, the newest per other repository, for the approval and for a `waves.start` by hand, which is refused while an upstream there has not merged

Invariants:
- Checks create nothing
- A repository is checked only while the plan's record does not name its store: what lies in a named one is the plan's own, also the branch a cut-off start left

Facts:
- `map` and `brainstorm` are reserved plan names
- A plan that is not approved gives null, not an error
- Only links between specifications of the same plan count for the cycle, which only records older than the field `after` can hold; no other link refuses a start
- A goal's upstreams in its own repository are looked through while they have no wave: what they need from other repositories the goal's wave needs too, since a wave's dependencies are fixed at its declaration
- Dependencies of upstream waves whose code the target already holds are not inherited: their commits may have been squashed since and would read as diverged
- Two diverged commits of one repository among a wave's dependencies throw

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
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`storeOf`](#interface-storeOf) | constant | ×4 | ×16 | The name of the plan store of `planName` in `repo`. | `packages/agent-factory/src/plan/plan-startable.ts:163` |
| [`GoalUpstreams`](#interface-GoalUpstreams) | type | ×2 | ×8 | What a goal waits for: the upstreams its links name (`linked`), and what its wave takes from other repositories when it… | `packages/agent-factory/src/plan/plan-startable.ts:75` |
| [`approvedSpecifications`](#interface-approvedSpecifications) | function | ×2 | ×2 | The approved plan record `planName` and its specifications, highest priority first; null when it is not approved.… | `packages/agent-factory/src/plan/plan-startable.ts:44-68` |
| [`goalUpstreams`](#interface-goalUpstreams) | function | ×2 | ×2 | What each of the goals `goalIds` of the plan store `store`, all built in its repository, waits for. `goalLinks`: of… | `packages/agent-factory/src/plan/plan-startable.ts:78-106` |
| [`holdingDeclaration`](#interface-holdingDeclaration) | function | ×2 | ×5 | The upstreams of a goal that keep its wave from being declared: the commits it takes from other repositories are fixed… | `packages/agent-factory/src/plan/plan-startable.ts:109-111` |
| [`requireStartable`](#interface-requireStartable) | function | ×2 | ×2 | Throws unless the approved plan may start: every refusal is checked before anything is created. | `packages/agent-factory/src/plan/plan-startable.ts:182-203` |
| [`storeTarget`](#interface-storeTarget) | function | ×2 | ×3 | The branch the plan's store in `repo` starts from and lands on: in the brainstorm's repository the plan's stored… | `packages/agent-factory/src/plan/plan-startable.ts:169-173` |
| [`ApprovedPlan`](#interface-ApprovedPlan) | type | ×1 | ×8 | `goalTitles`, `goalLinks`: of every live specification, also of other plans, by id. | `packages/agent-factory/src/plan/plan-startable.ts:38` |
| [`ApprovedSpecification`](#interface-ApprovedSpecification) | type | ×1 | ×12 | One specification as approval sees it: its links, those of them inside its plan (`buildsOn`) and the supervisor's… | `packages/agent-factory/src/plan/plan-startable.ts:36` |
| [`dependenciesByHand`](#interface-dependenciesByHand) | function | ×1 | ×1 | `waveDependencies` of a wave `waves.start` declares by hand for the goals `goalIds`; refused while an upstream in… | `packages/agent-factory/src/plan/plan-startable.ts:146-157` |
| [`elsewhereWithWave`](#interface-elsewhereWithWave) | function | ×1 | ×1 | The upstreams in other repositories that have a wave, with that wave. | `packages/agent-factory/src/plan/plan-startable.ts:114-116` |
| [`repositoriesOf`](#interface-repositoriesOf) | constant | ×1 | ×8 | The repositories the specifications are built in, each once. | `packages/agent-factory/src/plan/plan-startable.ts:160` |
| [`waveDependencies`](#interface-waveDependencies) | function | ×1 | ×1 | The dependencies of a new wave of the plan store `store`, whose goals wait for `goals`: per other repository, the… | `packages/agent-factory/src/plan/plan-startable.ts:130-140` |

<a id="interface-storeOf"></a>

**`storeOf`** · `packages/agent-factory/src/plan/plan-startable.ts:163` · constant · ×4 files · ×16 uses

```ts
export const storeOf
```

The name of the plan store of `planName` in `repo`.

<a id="interface-GoalUpstreams"></a>

**`GoalUpstreams`** · `packages/agent-factory/src/plan/plan-startable.ts:75` · type · ×2 files · ×8 uses

```ts
export type GoalUpstreams
```

What a goal waits for: the upstreams its links name (`linked`), and what its wave takes from other repositories when it
is declared. Without a wave, an upstream in the goal's repository is looked through: `elsewhere` holds the upstreams in
other repositories so reached, `inherited` the dependencies of the waves so reached whose code the target lacks.

<a id="interface-approvedSpecifications"></a>

**`approvedSpecifications`** · `packages/agent-factory/src/plan/plan-startable.ts:44-68` · function · ×2 files · ×2 uses

```ts
export async function approvedSpecifications(brainstorm: Brainstorm, planName: string): Promise<ApprovedPlan | null>
```

The approved plan record `planName` and its specifications, highest priority first; null when it is not approved.
`openQuestions`: open questions under the specifications' ideas; `missingLinks`: their links to no live record.

<a id="interface-goalUpstreams"></a>

**`goalUpstreams`** · `packages/agent-factory/src/plan/plan-startable.ts:78-106` · function · ×2 files · ×2 uses

```ts
export async function goalUpstreams(store: PlanState, goalIds: readonly string[], goalLinks: ReadonlyMap<string, GoalLink[]>): Promise<Map<string, GoalUpstreams>>
```

What each of the goals `goalIds` of the plan store `store`, all built in its repository, waits for. `goalLinks`: of every live specification.

<a id="interface-holdingDeclaration"></a>

**`holdingDeclaration`** · `packages/agent-factory/src/plan/plan-startable.ts:109-111` · function · ×2 files · ×5 uses

```ts
export function holdingDeclaration({ elsewhere }: GoalUpstreams): WaveUpstream[]
```

The upstreams of a goal that keep its wave from being declared: the commits it takes from other repositories are fixed then.

<a id="interface-requireStartable"></a>

**`requireStartable`** · `packages/agent-factory/src/plan/plan-startable.ts:182-203` · function · ×2 files · ×2 uses

```ts
export async function requireStartable(planName: string, approved: ApprovedPlan): Promise<void>
```

Throws unless the approved plan may start: every refusal is checked before anything is created.

<a id="interface-storeTarget"></a>

**`storeTarget`** · `packages/agent-factory/src/plan/plan-startable.ts:169-173` · function · ×2 files · ×3 uses

```ts
export async function storeTarget({ brainstormRepo, plan }: Pick<ApprovedPlan, "brainstormRepo" | "plan">, repo: string): Promise<string>
```

The branch the plan's store in `repo` starts from and lands on: in the brainstorm's repository the plan's stored
target; without one, and in any other repository, the branch checked out.

<a id="interface-ApprovedPlan"></a>

**`ApprovedPlan`** · `packages/agent-factory/src/plan/plan-startable.ts:38` · type · ×1 files · ×8 uses

```ts
export type ApprovedPlan
```

`goalTitles`, `goalLinks`: of every live specification, also of other plans, by id.

<a id="interface-ApprovedSpecification"></a>

**`ApprovedSpecification`** · `packages/agent-factory/src/plan/plan-startable.ts:36` · type · ×1 files · ×12 uses

```ts
export type ApprovedSpecification
```

One specification as approval sees it: its links, those of them inside its plan (`buildsOn`) and the supervisor's estimate.

<a id="interface-dependenciesByHand"></a>

**`dependenciesByHand`** · `packages/agent-factory/src/plan/plan-startable.ts:146-157` · function · ×1 files · ×1 uses

```ts
export async function dependenciesByHand(store: string, goalIds: readonly string[]): Promise<WaveDependency[] | undefined>
```

`waveDependencies` of a wave `waves.start` declares by hand for the goals `goalIds`; refused while an upstream in another
repository holds its declaration. Undefined when `store` is no plan store, which the declaration refuses.

<a id="interface-elsewhereWithWave"></a>

**`elsewhereWithWave`** · `packages/agent-factory/src/plan/plan-startable.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function elsewhereWithWave(upstreams: readonly WaveUpstream[]): (WaveUpstream & { wave: WaveFold })[]
```

The upstreams in other repositories that have a wave, with that wave.

<a id="interface-repositoriesOf"></a>

**`repositoriesOf`** · `packages/agent-factory/src/plan/plan-startable.ts:160` · constant · ×1 files · ×8 uses

```ts
export const repositoriesOf
```

The repositories the specifications are built in, each once.

<a id="interface-waveDependencies"></a>

**`waveDependencies`** · `packages/agent-factory/src/plan/plan-startable.ts:130-140` · function · ×1 files · ×1 uses

```ts
export async function waveDependencies(store: string, goals: readonly GoalUpstreams[]): Promise<WaveDependency[]>
```

The dependencies of a new wave of the plan store `store`, whose goals wait for `goals`: per other repository, the
newest of the store's current dependency, the merged commits of the upstreams there and what the waves they build on
in their own repository depend on: their code, which the wave gets, needs those.
