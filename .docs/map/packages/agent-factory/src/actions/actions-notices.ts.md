# `packages/agent-factory/src/actions/actions-notices.ts`

Actions with which the Pi plugin fetches the notices due to a session and gives back the undelivered ones

Notices tell a session that background work ended or needs an answer. The plugin's notifier runs inside the agent's process or, for a supervisor thread of another program, in the factory's tool server: it asks here, sends what it is given, gives back what it could not deliver, retries the interrupted work it is told of and asks again.

Consumes:
- The notices of all namespaces from `namespaces.ts`, imported when `notices.pending` runs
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
- `namespaces.ts` must not be imported when this module loads: it loads every namespace, this one too, so a static import would be a cycle

Facts:
- The look claims, so it counts as a mutating action: calling it by hand takes notices away from the session

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOTICES`](#interface-NOTICES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-notices.ts:20-93` |

<a id="interface-NOTICES"></a>

**`NOTICES`** · `packages/agent-factory/src/actions/actions-notices.ts:20-93` · constant · ×0 files · ×0 uses

```ts
export const NOTICES
```
