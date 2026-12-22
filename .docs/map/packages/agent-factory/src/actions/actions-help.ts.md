# `packages/agent-factory/src/actions/actions-help.ts`

The help namespace: one action's full text, or every action one line each, rendered by `agentActions` (`action.ts`).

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
