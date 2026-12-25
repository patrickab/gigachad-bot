# `packages/agent-factory/src/pi/notifier.ts`

Watches the factory's records and delivers news of tasks, waves and scouts to the session that started them

Factory work runs in the background for a long time, and the session that started it must hear when something finishes, fails or needs an answer. The notifier watches the record files, asks the factory core what is due and hands the claimed notices to its session. The same look also supplies the data for the waves widget.

Consumes:
- The core's `notices.pending`, through the CLI child: it decides what is due, claims it and says when a notice it held back is due; `notices.release` undoes the claims of what was not delivered
- File system events in the directories that call names
- From its session: which scouts a tool call is already waiting for, by `send` throwing or rejecting that a notice was not delivered, and by `canDeliver` whether a look may claim at all
- The marker a task's writer leaves in the tasks folder after each new state, and the removal of the task's lock there
- The announced end of a factory tool call of its own session, made in the same process

Provides:
- Each claimed notice handed to the session, with at most one turn started per look
- The retry of interrupted work the core claimed, told to the session right after each one, or by the next look when that delivery failed
- Every failure of a look, retry, release or delivery to the required `onError`; one error object shared by several notices once
- The input of the waves widget after each look, except one that failed, made retries or was stopped, to a session that passes a callback for it; without the callback looks build no tree
- To a session that asks, after each look that made no retries, whether a notice may still follow

Invariants:
- Looks never overlap; a change during a look causes another one
- A stopped notifier sends nothing: what its running look claimed is released
- A look that `canDeliver` refuses claims nothing, but still releases earlier undelivered claims first
- Open work is reported while a notice is held or undelivered, whatever the work's state: a delivery record is not dropped before it is told
- A file is stamped before the read that finds its work final: a stamp taken afterwards would hide a write in between for good
- Finished tasks and waves, reported scouts and other sessions' settled tasks are skipped later only after a look whose notices were all delivered
- The session's finished tasks and waves are skipped only while their file still has that stamp; reported scouts and other sessions' settled tasks are skipped for good
- For a session with work of its own every notice needs a change in a watched folder or a time of its own: transcripts are not watched, so no look comes along by chance

State:
- In memory per session: watchers, finished tasks and waves with their file stamps, reported scouts, settled tasks of other sessions, claims still to release and notices of made retries still to tell, the ids of its own tasks, the time a held notice is due

Facts:
- A look waits for the promises of `send`, so a send that never settles stops that session's looks
- The calls of a look have no time limit; `stop()` therefore waits at most 5 s for a running look, and a process that ends then loses that look's claims
- A retry that was made keeps its claim even when its notice was not delivered, or it would be made again; the notice is kept in memory only and is lost when the notifier stops before the next look, or during the retry call
- A failed release is tried again at the start of the next look; a stopped notifier has no next look
- The look every 60 s is the only signal of what changes no file: a runner that died, an agent gone silent
- Runner `.log` files are ignored, since they are written all the time
- A failed retry is not repeated; the next look reports the interruption instead
- A task already finished at its first read, and a wave first found finished, is read once more before it is skipped, because no earlier stamp exists
- A look or delivery that failed is followed by one more look after 10 s; a second failure in a row waits for the 60 s look
- The removal of a task's lock is all that is heard of a runner of an older release, which writes no marker
- The marker of a task that is not this session's starts no look; one heard while the look runs that finds the task to be its own does
- A folder watched from now on makes another look follow, because a write between the read and the watch was not heard
- The folders all sessions share are watched only once a look named them, which it does when it read work of the session's own; they then stay watched until the notifier stops
- Until then own work is found by the 60 s look or by the look after a factory call of its session; a command typed in a shell runs in another process and is heard only by the 60 s look
- Which waves are finished comes from the settled ids of a look, never from its tree, so a session that draws nothing skips them too
- An edit of the brainstorm starts a look only in a session that draws the widget
- The open-work callback must run before the return for a missing tree: engine sessions draw none

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](thread-supervisors.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startNotifier`](#interface-startNotifier) | function | ×3 | ×3 |  | `packages/agent-factory/src/pi/notifier.ts:92-332` |
| [`Notifier`](#interface-Notifier) | interface | ×2 | ×2 |  | `packages/agent-factory/src/pi/notifier.ts:67-75` |
| [`NotifierOptions`](#interface-NotifierOptions) | interface | ×1 | ×4 |  | `packages/agent-factory/src/pi/notifier.ts:40-65` |

<a id="interface-startNotifier"></a>

**`startNotifier`** · `packages/agent-factory/src/pi/notifier.ts:92-332` · function · ×3 files · ×3 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

<a id="interface-Notifier"></a>

**`Notifier`** · `packages/agent-factory/src/pi/notifier.ts:67-75` · interface · ×2 files · ×2 uses

```ts
export interface Notifier
```

<a id="interface-NotifierOptions"></a>

**`NotifierOptions`** · `packages/agent-factory/src/pi/notifier.ts:40-65` · interface · ×1 files · ×4 uses

```ts
export interface NotifierOptions
```
