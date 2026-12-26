# `packages/agent-factory/src/actions/actions-notices.ts`

Actions with which the Pi plugin fetches the notices due to a session and gives back the undelivered ones

Notices tell a session that background work ended or needs an answer. The plugin's notifier runs inside the agent's process or, for a supervisor thread of another program, in the factory's tool server: it asks here, sends what it is given, gives back what it could not deliver, retries the interrupted work it is told of and asks again.

Consumes:
- The notices of all namespaces, handed in as a function by the module that assembles them
- What only the plugin knows: the session, its last turn and the ids it need not read again

Provides:
- Due notices, retries, what the plugin draws and watches, and when a notice held back is due
- The undoing of claims whose notices or pool messages were not delivered, so a later look answers them again
- A claim on a waited scout's report, true only for the first caller
- The record that pool messages were delivered, after which no look answers them again

Invariants:
- Every notice answered is claimed, so no other call answers it again unless its claims are released
- No action here has a view, so no agent is offered them
- Pool messages are answered only to a caller that names its notifier and its process, which must outlive the call: a claim of a dead process is void

Facts:
- The look claims, so it counts as a mutating action: calling it by hand takes notices away from the session

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noticesNamespace`](#interface-noticesNamespace) | function | ×1 | ×1 | The namespace; `namespaceNotices` (`namespaces.ts`) turns the items a look read into every namespace's notices. | `packages/agent-factory/src/actions/actions-notices.ts:21-94` |

<a id="interface-noticesNamespace"></a>

**`noticesNamespace`** · `packages/agent-factory/src/actions/actions-notices.ts:21-94` · function · ×1 files · ×1 uses

```ts
export function noticesNamespace(namespaceNotices: NamespaceNotices)
```

The namespace; `namespaceNotices` (`namespaces.ts`) turns the items a look read into every namespace's notices.
