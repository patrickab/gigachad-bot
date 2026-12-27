# `packages/agent-factory/src/actions/actions-help.ts`

Action that explains the factory's actions: a one-line list of all of them, or one in full

An agent's tool carries a one-line summary per offered action and one merged description per parameter. This is where the supervisor, coders and documenters, the roles offered it, look up exact fields, answers and refusals, and learn how to run an action their tool does not offer from a shell.

Consumes:
- The complete action table of `namespaces.ts`, imported inside the action's run

Provides:
- Help for every action, whether or not the caller is offered it

Invariants:
- The table must not be imported when this module loads: it is built from the namespaces, this one among them, and a read of another action would load them all

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HELP`](#interface-HELP) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-help.ts:10-37` |

<a id="interface-HELP"></a>

**`HELP`** · `packages/agent-factory/src/actions/actions-help.ts:10-37` · constant · ×0 files · ×0 uses

```ts
export const HELP
```
