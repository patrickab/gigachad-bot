# `packages/agent-factory/src/actions/actions-notices.ts`

The notices namespace: the notifier's look in the core (contract plugin-calls). `notices.pending` claims what is due to…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noticesNamespace`](#interface-noticesNamespace) | function | ×1 | ×1 | The namespace; `namespaceNotices` (`namespaces.ts`) turns the items a look read into every namespace's notices. | `packages/agent-factory/src/actions/actions-notices.ts:20-62` |

<a id="interface-noticesNamespace"></a>

**`noticesNamespace`** · `packages/agent-factory/src/actions/actions-notices.ts:20-62` · function · ×1 files · ×1 uses

```ts
export function noticesNamespace(namespaceNotices: NamespaceNotices)
```

The namespace; `namespaceNotices` (`namespaces.ts`) turns the items a look read into every namespace's notices.
