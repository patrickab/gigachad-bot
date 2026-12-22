# `packages/agent-factory/src/actions/namespaces.ts`

The namespace modules (`action.ts`), one line each: settings, tasks, waves first, then the others sorted. Their order…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-grants.ts`](actions-grants.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-insights.ts`](actions-insights.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-notices.ts`](actions-notices.ts.md)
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
- [`packages/agent-factory/src/actions/factory-tool.ts`](factory-tool.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](#interface-callAction) | function | ×6 | ×9 | Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. | `packages/agent-factory/src/actions/namespaces.ts:131` |
| [`ActionName`](#interface-ActionName) | type | ×4 | ×9 | The name of an action of a namespace in `NAMESPACES`. | `packages/agent-factory/src/actions/namespaces.ts:67` |
| [`ACTIONS`](#interface-ACTIONS) | constant | ×3 | ×12 | Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load. | `packages/agent-factory/src/actions/namespaces.ts:75-83` |
| [`ActionResult`](#interface-ActionResult) | type | ×3 | ×3 | What the action `N` answers. | `packages/agent-factory/src/actions/namespaces.ts:72` |
| [`CallOptions`](#interface-CallOptions) | interface | ×2 | ×3 | `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the… | `packages/agent-factory/src/actions/namespaces.ts:91-97` |
| [`NAMESPACES`](#interface-NAMESPACES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/namespaces.ts:36-54` |
| [`namespaceNotices`](#interface-namespaceNotices) | function | ×0 | ×0 | The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order. | `packages/agent-factory/src/actions/namespaces.ts:57-61` |

<a id="interface-callAction"></a>

**`callAction`** · `packages/agent-factory/src/actions/namespaces.ts:131` · function · ×6 files · ×9 uses

```ts
export async function callAction<N extends ActionName>(name: N, params?: unknown, options?: CallOptions): Promise<ActionResult<N>>
```

Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`.

<a id="interface-ActionName"></a>

**`ActionName`** · `packages/agent-factory/src/actions/namespaces.ts:67` · type · ×4 files · ×9 uses

```ts
export type ActionName
```

The name of an action of a namespace in `NAMESPACES`.

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `packages/agent-factory/src/actions/namespaces.ts:75-83` · constant · ×3 files · ×12 uses

```ts
export const ACTIONS
```

Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load.

<a id="interface-ActionResult"></a>

**`ActionResult`** · `packages/agent-factory/src/actions/namespaces.ts:72` · type · ×3 files · ×3 uses

```ts
export type ActionResult<N extends ActionName>
```

What the action `N` answers.

<a id="interface-CallOptions"></a>

**`CallOptions`** · `packages/agent-factory/src/actions/namespaces.ts:91-97` · interface · ×2 files · ×3 uses

```ts
export interface CallOptions
```

`cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
environment of every runner the action starts (default `process.env`). `origin`: the calling Pi session's id
(`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from, the
supervisor unless the orchestrator's `factory` tool calls.

<a id="interface-NAMESPACES"></a>

**`NAMESPACES`** · `packages/agent-factory/src/actions/namespaces.ts:36-54` · constant · ×1 files · ×1 uses

```ts
export const NAMESPACES
```

<a id="interface-namespaceNotices"></a>

**`namespaceNotices`** · `packages/agent-factory/src/actions/namespaces.ts:57-61` · function · ×0 files · ×0 uses

```ts
export function namespaceNotices(looked: LookedItems): Notice[]
```

The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order.
