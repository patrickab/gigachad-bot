# `packages/agent-factory/src/actions/namespaces.ts`

Collects all factory actions into one table and runs any of them by name after checking its parameters
Entry: Every factory action, called by name with JSON parameters

This is the single door to the factory's actions: the command line, the agents' tool and other programs all go through it; the command line's `slot` and `borrow`, which run a shell command, are no actions and do not. A new group of actions becomes available by being listed here.

Consumes:
- The namespace value of each action module in this directory

Provides:
- Action names and result types derived from the declared namespaces
- Plain JSON on success and only the factory's own error type on failure
- The notices of all namespaces in one fixed order

Invariants:
- Only this module and tests import the action modules; the help and notices ones get the table and notices handed in, so none imports back
- Two namespaces naming the same action fail on load

State:
- Compiled parameter validators, kept in memory per action from its first call

Facts:
- The order of the list is visible: it orders the action list, the tool description and the notices
- A null parameter counts as absent, and a required repository left out becomes the caller's directory
- An unknown field is refused with the valid ones named, so a caller can correct itself
- Processes an action starts inherit the environment given by the caller, or the whole process environment without one; the `factory` command gives none, so gigachad's backend strips its secrets from the environment of the command itself; an architect gets the process environment either way

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-explainers.ts`](actions-explainers.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-grants.ts`](actions-grants.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-insights.ts`](actions-insights.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-messages.ts`](actions-messages.ts.md)
- [`packages/agent-factory/src/actions/actions-notices.ts`](actions-notices.ts.md)
- [`packages/agent-factory/src/actions/actions-planner.ts`](actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-release.ts`](actions-release.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](actions-workspaces.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](factory-tool.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](#interface-callAction) | function | ×7 | ×12 | Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. | `packages/agent-factory/src/actions/namespaces.ts:137` |
| [`ActionName`](#interface-ActionName) | type | ×4 | ×9 | The name of an action of a namespace in `NAMESPACES`. | `packages/agent-factory/src/actions/namespaces.ts:75` |
| [`ACTIONS`](#interface-ACTIONS) | constant | ×3 | ×12 | Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load. | `packages/agent-factory/src/actions/namespaces.ts:83-91` |
| [`ActionResult`](#interface-ActionResult) | type | ×3 | ×3 | What the action `N` answers. | `packages/agent-factory/src/actions/namespaces.ts:80` |
| [`CallOptions`](#interface-CallOptions) | interface | ×2 | ×3 | `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the… | `packages/agent-factory/src/actions/namespaces.ts:99-105` |
| [`NAMESPACES`](#interface-NAMESPACES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/namespaces.ts:40-62` |
| [`namespaceNotices`](#interface-namespaceNotices) | function | ×0 | ×0 | The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order. | `packages/agent-factory/src/actions/namespaces.ts:65-69` |

<a id="interface-callAction"></a>

**`callAction`** · `packages/agent-factory/src/actions/namespaces.ts:137` · function · ×7 files · ×12 uses

```ts
export async function callAction<N extends ActionName>(name: N, params?: unknown, options?: CallOptions): Promise<ActionResult<N>>
```

Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`.

<a id="interface-ActionName"></a>

**`ActionName`** · `packages/agent-factory/src/actions/namespaces.ts:75` · type · ×4 files · ×9 uses

```ts
export type ActionName
```

The name of an action of a namespace in `NAMESPACES`.

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `packages/agent-factory/src/actions/namespaces.ts:83-91` · constant · ×3 files · ×12 uses

```ts
export const ACTIONS
```

Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load.

<a id="interface-ActionResult"></a>

**`ActionResult`** · `packages/agent-factory/src/actions/namespaces.ts:80` · type · ×3 files · ×3 uses

```ts
export type ActionResult<N extends ActionName>
```

What the action `N` answers.

<a id="interface-CallOptions"></a>

**`CallOptions`** · `packages/agent-factory/src/actions/namespaces.ts:99-105` · interface · ×2 files · ×3 uses

```ts
export interface CallOptions
```

`cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
environment of every runner the action starts (default `process.env`). `origin`: the calling Pi session's id
(`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from, the
supervisor unless the orchestrator's `factory` tool calls.

<a id="interface-NAMESPACES"></a>

**`NAMESPACES`** · `packages/agent-factory/src/actions/namespaces.ts:40-62` · constant · ×1 files · ×1 uses

```ts
export const NAMESPACES
```

<a id="interface-namespaceNotices"></a>

**`namespaceNotices`** · `packages/agent-factory/src/actions/namespaces.ts:65-69` · function · ×0 files · ×0 uses

```ts
export function namespaceNotices(looked: LookedItems): Notice[]
```

The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order.
