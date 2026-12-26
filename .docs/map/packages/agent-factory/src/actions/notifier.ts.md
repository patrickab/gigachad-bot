# `packages/agent-factory/src/actions/notifier.ts`

Watches for news of background factory work and delivers it as notices into the session that supervises it.

A supervising session would otherwise have to poll to learn that its task or wave finished, asked a question or died. The Pi plugin and the tool server's thread supervisors start one notifier per session; it watches the factory's files, asks the core which notices are due and hands them to the session.

Consumes:
- The `notices.pending`, `notices.delivered` and `notices.release` actions through the CLI child (`factoryCall`), which decide and claim the notices
- The `waves.retry` and `tasks.retry` actions, for interrupted work a look claimed
- The marker files and locks in the tasks dir and the folders a look names to watch
- The caller's `send`, which delivers one notice to the session

Provides:
- Looks triggered by watched files, by the time a look names for a held notice, by a retry after a failure and by a slow safety-net timer, never two at once
- At most one turn started per look's notices
- Notices that could not be delivered are given back and due again at the next look
- A `stop` that waits for a running look and for messages under way, for a bounded time
- Pool messages claimed in the name of this notifier and process, recorded as delivered once `send` resolved, for which no look waits

Invariants:
- A final task or wave is skipped only while its file is unchanged since a stamp taken before the read that found it final
- Claimed notices not delivered are released, except those of a retry already made, which wait in memory
- While messages are under way or their outcome is not recorded, looks claim no other message: none overtakes them, and an own claim a look finds is one a failed look left behind

State:
- In memory per notifier: watchers, timers, the finished tasks, waves and scouts it skips, unreleased claims and untold retry notices

Facts:
- The waits are module constants: 500 ms debounce, 60 s slow look, 10 s retry and 5 s wait in `stop`; debounce and stop wait can be set per notifier, which only tests do
- A look costs a child process, which is why a second failure in a row waits for the slow look
- Timers and watchers are unreferenced, so they do not keep the process alive
- Of the folder of message markers only the marker of its own session starts a look
- A look that could not fetch the pool messages delivers the notices, reports why and is repeated after 10 s
- A look follows each delivery of messages, for what came meanwhile; after a failed one it follows at once only when a look passed messages by, else after 10 s, and after a second failure in a row at the slow look

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](thread-supervisors.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startNotifier`](#interface-startNotifier) | function | ×3 | ×3 |  | `packages/agent-factory/src/actions/notifier.ts:106-422` |
| [`Notifier`](#interface-Notifier) | interface | ×2 | ×2 |  | `packages/agent-factory/src/actions/notifier.ts:77-85` |
| [`NotifierOptions`](#interface-NotifierOptions) | interface | ×1 | ×4 |  | `packages/agent-factory/src/actions/notifier.ts:44-75` |

<a id="interface-startNotifier"></a>

**`startNotifier`** · `packages/agent-factory/src/actions/notifier.ts:106-422` · function · ×3 files · ×3 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

<a id="interface-Notifier"></a>

**`Notifier`** · `packages/agent-factory/src/actions/notifier.ts:77-85` · interface · ×2 files · ×2 uses

```ts
export interface Notifier
```

<a id="interface-NotifierOptions"></a>

**`NotifierOptions`** · `packages/agent-factory/src/actions/notifier.ts:44-75` · interface · ×1 files · ×4 uses

```ts
export interface NotifierOptions
```
