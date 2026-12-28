# `packages/agent-factory/src/actions/action-loading.ts`

Loads a factory action by name and runs it with its parameters checked against the action's schema.

Consumes:
- The namespace modules that declare the actions

Provides:
- Unknown fields, wrong types and unknown actions are refused as `invalid`; results are plain JSON, errors are `FactoryError`

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-explainers.ts`](actions-explainers.ts.md)
- [`packages/agent-factory/src/actions/actions-figures.ts`](actions-figures.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-grants.ts`](actions-grants.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-insights.ts`](actions-insights.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-notices.ts`](actions-notices.ts.md)
- [`packages/agent-factory/src/actions/actions-planner.ts`](actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-release.ts`](actions-release.ts.md)
- [`packages/agent-factory/src/actions/actions-reviews.ts`](actions-reviews.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](actions-workspaces.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CallOptions`](#interface-CallOptions) | interface | ×3 | ×7 | `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the… | `packages/agent-factory/src/actions/action-loading.ts:61-67` |
| [`callAction`](#interface-callAction) | function | ×2 | ×3 | Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. | `packages/agent-factory/src/actions/action-loading.ts:94-106` |
| [`NAMESPACE_LOADERS`](#interface-NAMESPACE_LOADERS) | constant | ×1 | ×2 | `prefixes`: the first name segments of the namespace's actions. | `packages/agent-factory/src/actions/action-loading.ts:21-44` |
| [`loadAction`](#interface-loadAction) | function | ×0 | ×0 | The action `name`, loading its namespace only; undefined for a name that is none. | `packages/agent-factory/src/actions/action-loading.ts:47-53` |

<a id="interface-CallOptions"></a>

**`CallOptions`** · `packages/agent-factory/src/actions/action-loading.ts:61-67` · interface · ×3 files · ×7 uses

```ts
export interface CallOptions
```

`cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
environment of every runner the action starts (default `process.env`). `origin`: the calling Pi session's id
(`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from, the
supervisor unless the orchestrator's `factory` tool calls.

<a id="interface-callAction"></a>

**`callAction`** · `packages/agent-factory/src/actions/action-loading.ts:94-106` · function · ×2 files · ×3 uses

```ts
export async function callAction(name: string, params: unknown, options: CallOptions = {}): Promise<unknown>
```

Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`.

<a id="interface-NAMESPACE_LOADERS"></a>

**`NAMESPACE_LOADERS`** · `packages/agent-factory/src/actions/action-loading.ts:21-44` · constant · ×1 files · ×2 uses

```ts
export const NAMESPACE_LOADERS
```

`prefixes`: the first name segments of the namespace's actions.

<a id="interface-loadAction"></a>

**`loadAction`** · `packages/agent-factory/src/actions/action-loading.ts:47-53` · function · ×0 files · ×0 uses

```ts
export async function loadAction(name: string): Promise<AnyAction | undefined>
```

The action `name`, loading its namespace only; undefined for a name that is none.
