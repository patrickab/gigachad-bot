# `packages/agent-factory/src/actions/actions-help.ts`

Action that explains the factory's actions: a one-line list of all of them, or one in full

An agent's tool carries a one-line summary per offered action and one merged description per parameter. This is where the supervisor, coders and documenters, the roles offered it, look up exact fields, answers and refusals, and learn how to run an action their tool does not offer from a shell.

Consumes:
- The complete action table, handed in as a function by the module that builds it

Provides:
- Help for every action, whether or not the caller is offered it

Invariants:
- The table is read at each run, not on load: it is built from the namespaces, this one among them

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`helpNamespace`](#interface-helpNamespace) | function | ×1 | ×1 | The namespace; `actionTable` answers every action by name. | `packages/agent-factory/src/actions/actions-help.ts:11-40` |

<a id="interface-helpNamespace"></a>

**`helpNamespace`** · `packages/agent-factory/src/actions/actions-help.ts:11-40` · function · ×1 files · ×1 uses

```ts
export function helpNamespace(actionTable: () => Readonly<Record<string, ActionSpec>>)
```

The namespace; `actionTable` answers every action by name.
