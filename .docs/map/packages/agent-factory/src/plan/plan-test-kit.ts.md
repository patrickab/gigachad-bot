# `packages/agent-factory/src/plan/plan-test-kit.ts`

Test helpers that set up a repository for plans and write a started plan by hand.

Consumes:
- The case folder and commit helper of the wave test fixture
- The brainstorm logs and plan events, written directly

Provides:
- A new repository with a committed `factory.yaml` on `main`, unregistered or registered with the factory
- A plan marked as started without approval: its store is declared and recorded, with no central branch or worktree of its own

Facts:
- The repository helpers build in the wave fixture and also set what it leaves out: `MEMORY_STORE_ROOT` in the process environment and the factory home's `models.yaml`
- The hand-started plan uses the repository itself as its worktree, `main` as target and no supervising origin
- Starting by hand and recording stores need no fixture

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startPlanByHand`](#interface-startPlanByHand) | function | ×1 | ×1 | Starts the plan record `planId` in `repo` without its approval: a store that is declared and recorded, with neither a… | `packages/agent-factory/src/plan/plan-test-kit.ts:51-57` |
| [`FACTORY_YAML`](#interface-FACTORY_YAML) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-test-kit.ts:18` |
| [`recordPlanStores`](#interface-recordPlanStores) | function | ×0 | ×0 | Adds `stores` to those the plan record `planId` of the brainstorm names as started. | `packages/agent-factory/src/plan/plan-test-kit.ts:41-45` |
| [`registeredRepoOnMain`](#interface-registeredRepoOnMain) | function | ×0 | ×0 | `repoOnMain`, registered with the factory. | `packages/agent-factory/src/plan/plan-test-kit.ts:34-38` |
| [`repoOnMain`](#interface-repoOnMain) | function | ×0 | ×0 | A new, unregistered repository `name` of the case, factory.yaml `config` committed on its `main`. | `packages/agent-factory/src/plan/plan-test-kit.ts:21-31` |

<a id="interface-startPlanByHand"></a>

**`startPlanByHand`** · `packages/agent-factory/src/plan/plan-test-kit.ts:51-57` · function · ×1 files · ×1 uses

```ts
export async function startPlanByHand(brainstormRepo: string, planId: string, repo = brainstormRepo): Promise<string>
```

Starts the plan record `planId` in `repo` without its approval: a store that is declared and recorded, with neither a
central branch nor a worktree of its own. Answers the store.

<a id="interface-FACTORY_YAML"></a>

**`FACTORY_YAML`** · `packages/agent-factory/src/plan/plan-test-kit.ts:18` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_YAML
```

<a id="interface-recordPlanStores"></a>

**`recordPlanStores`** · `packages/agent-factory/src/plan/plan-test-kit.ts:41-45` · function · ×0 files · ×0 uses

```ts
export async function recordPlanStores(brainstormRepo: string, planId: string, ...stores: string[]): Promise<void>
```

Adds `stores` to those the plan record `planId` of the brainstorm names as started.

<a id="interface-registeredRepoOnMain"></a>

**`registeredRepoOnMain`** · `packages/agent-factory/src/plan/plan-test-kit.ts:34-38` · function · ×0 files · ×0 uses

```ts
export async function registeredRepoOnMain(name?: string): Promise<string>
```

`repoOnMain`, registered with the factory.

<a id="interface-repoOnMain"></a>

**`repoOnMain`** · `packages/agent-factory/src/plan/plan-test-kit.ts:21-31` · function · ×0 files · ×0 uses

```ts
export function repoOnMain(name = "repo", config = FACTORY_YAML): string
```

A new, unregistered repository `name` of the case, factory.yaml `config` committed on its `main`.
