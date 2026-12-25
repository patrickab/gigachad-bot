# `packages/agent-factory/src/pi/notifier.ts`

Watches the factory's records and delivers news of tasks, waves and scouts to the session that started them

Factory work runs in the background for a long time, and the session that started it must hear when something finishes, fails or needs an answer. The notifier watches the record files, asks the factory core what is due and hands the claimed notices to its session. The same look also supplies the data for the waves widget.

Consumes:
- The core's `notices.pending`, through the CLI child: it decides what is due and claims it
- File system events in the directories that call names
- From its owner: which scouts a tool call is already waiting for, and optionally whether it may deliver now

Provides:
- Each claimed notice handed to the session, with at most one turn started per look
- The retry of interrupted work the core claimed, told to the session
- The input of the waves widget and whether the session's own work is still open, after each look except one that failed or made retries

Invariants:
- Looks never overlap; a change during a look causes another one
- Nothing is claimed while the owner says it cannot deliver
- A file is stamped before the read that finds its work final: a stamp taken afterwards would hide a write in between for good
- The session's finished tasks and waves are skipped only while their file still has that stamp; reported scouts and other sessions' settled tasks are skipped for good

State:
- In memory per session: watchers, finished tasks and waves with their file stamps, reported scouts and settled tasks of other sessions

Facts:
- Stopping aborts a running look, so notices it had not claimed go to the next deliverer; one stopped between its claim and its answer loses them
- A slow periodic look is needed besides the watchers: a runner that died changes no file
- Runner `.log` files are ignored, since they are written all the time
- A failed retry is not repeated; the next look reports the interruption instead
- A task already finished at its first read, and a wave first found finished, is read once more before it is skipped, because no earlier stamp exists

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](thread-supervisors.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startNotifier`](#interface-startNotifier) | function | ×3 | ×3 |  | `packages/agent-factory/src/pi/notifier.ts:58-221` |
| [`Notifier`](#interface-Notifier) | interface | ×2 | ×2 |  | `packages/agent-factory/src/pi/notifier.ts:43-47` |
| [`NotifierOptions`](#interface-NotifierOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/notifier.ts:25-41` |

<a id="interface-startNotifier"></a>

**`startNotifier`** · `packages/agent-factory/src/pi/notifier.ts:58-221` · function · ×3 files · ×3 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

<a id="interface-Notifier"></a>

**`Notifier`** · `packages/agent-factory/src/pi/notifier.ts:43-47` · interface · ×2 files · ×2 uses

```ts
export interface Notifier
```

<a id="interface-NotifierOptions"></a>

**`NotifierOptions`** · `packages/agent-factory/src/pi/notifier.ts:25-41` · interface · ×0 files · ×0 uses

```ts
export interface NotifierOptions
```
