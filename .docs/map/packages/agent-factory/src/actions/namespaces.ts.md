# `packages/agent-factory/src/actions/namespaces.ts`

Builds the complete table of factory actions with its types, loading every group of actions at once.
Entry: Every factory action as one table, callable by name with JSON parameters

Callers that need all actions, such as the agents' tool, the help action and programs importing the package, read this table. A caller that runs one action in a new process takes `action-loading.ts` instead, which holds the list of action groups and the parameter check and loads only the group it needs.

Consumes:
- The list of namespace loaders and `callAction` of `action-loading.ts`

Provides:
- The table of all actions and the namespaces in the list's order, ready as soon as the import resolves
- Action names and result types derived from the loaded namespaces
- `callAction` typed by action name, run by `action-loading.ts`
- The notices of all namespaces in that same order

Invariants:
- No action namespace imports this module on load: help and `notices.pending` import it inside their runs, else it would be a cycle
- Two namespaces naming the same action fail when this module loads

Facts:
- Importing it loads every action module (top-level await), so a module on a light read path must not import it at run time
- A new namespace is added in `action-loading.ts`, not here

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)

## Imported by

- [`packages/agent-factory/scripts/answer-samples.ts`](../../scripts/answer-samples.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-notices.ts`](actions-notices.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](factory-tool.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](#interface-callAction) | function | ×7 | ×11 | Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. | `packages/agent-factory/src/actions/namespaces.ts:46` |
| [`ActionName`](#interface-ActionName) | type | ×4 | ×9 | The name of an action of a namespace in `NAMESPACES`. | `packages/agent-factory/src/actions/namespaces.ts:27` |
| [`ActionResult`](#interface-ActionResult) | type | ×3 | ×3 | What the action `N` answers. | `packages/agent-factory/src/actions/namespaces.ts:32` |
| [`ACTIONS`](#interface-ACTIONS) | constant | ×2 | ×6 | Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load. | `packages/agent-factory/src/actions/namespaces.ts:35-43` |
| [`CallOptions`](action-loading.ts.md#interface-CallOptions) | re-export | ×2 | ×4 | from packages/agent-factory/src/actions/action-loading.ts | `packages/agent-factory/src/actions/namespaces.ts:10` |
| [`NAMESPACES`](#interface-NAMESPACES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/namespaces.ts:14` |
| [`namespaceNotices`](#interface-namespaceNotices) | function | ×1 | ×1 | The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order. | `packages/agent-factory/src/actions/namespaces.ts:17-21` |

<a id="interface-callAction"></a>

**`callAction`** · `packages/agent-factory/src/actions/namespaces.ts:46` · function · ×7 files · ×11 uses

```ts
export async function callAction<N extends ActionName>(name: N, params?: unknown, options?: CallOptions): Promise<ActionResult<N>>
```

Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`.

<a id="interface-ActionName"></a>

**`ActionName`** · `packages/agent-factory/src/actions/namespaces.ts:27` · type · ×4 files · ×9 uses

```ts
export type ActionName
```

The name of an action of a namespace in `NAMESPACES`.

<a id="interface-ActionResult"></a>

**`ActionResult`** · `packages/agent-factory/src/actions/namespaces.ts:32` · type · ×3 files · ×3 uses

```ts
export type ActionResult<N extends ActionName>
```

What the action `N` answers.

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `packages/agent-factory/src/actions/namespaces.ts:35-43` · constant · ×2 files · ×6 uses

```ts
export const ACTIONS
```

Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load.

<a id="interface-CallOptions"></a>

**`CallOptions`** · `packages/agent-factory/src/actions/namespaces.ts:10` · re-export · ×2 files · ×4 uses

Defined in [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md#interface-CallOptions)

<a id="interface-NAMESPACES"></a>

**`NAMESPACES`** · `packages/agent-factory/src/actions/namespaces.ts:14` · constant · ×1 files · ×1 uses

```ts
export const NAMESPACES: readonly LoadedNamespace[]
```

<a id="interface-namespaceNotices"></a>

**`namespaceNotices`** · `packages/agent-factory/src/actions/namespaces.ts:17-21` · function · ×1 files · ×1 uses

```ts
export function namespaceNotices(looked: LookedItems): Notice[]
```

The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order.
