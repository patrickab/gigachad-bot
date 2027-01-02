# `packages/harness-bridge/src/pi/service/sessions.ts`

Holds the state of all Pi sessions: creates and lists them, runs their turns and owns their Pi processes.

It is the shared core the session features of the service build on. A turn enters here, takes the session's writer lock, gets a Pi process and is announced when it ends. Features hook into these steps instead of starting a session's process themselves; the lifecycle feature and moving a session do close an idle one.

Consumes:
- The session catalogue, which reads summaries from the session files alone
- The writer lock and the event log of the service
- Archive, pin and visibility marks, laid over the catalogue's summaries
- That Pi answers its first request only after it appended its start-up entries and ran its extensions' start hooks

Provides:
- Session creation, summaries, lists, transcripts and turn results
- Hooks for turn start and end, new Pi processes and deleted sessions
- A turn-starting hook the turn waits for before its marker goes to Pi; a rejecting listener fails the turn, and a run Pi started by itself does not wait
- A turn-ended hook that also tells whether the turn's end event gets stored
- Writing to an idle session through its Pi process, checked as a turn start is
- The Pi process of a running turn, waited for while the turn starts until that process holds the whole file
- The one rule for restarting an outdated Pi process before it is written through (it lacks entries of its file, or holds a replaced stdio key); `writeThroughPiHoldingLock` gives it to a caller that already holds the writer lock
- The one rule for a starting Pi's own entries: the writer lock of the turn or write that started the process is held until that Pi answered a first request or is gone, so the entries count as the service's own
- What an idle Pi appends by itself is recorded as the service's own write, unless the file also holds another writer's entries or the process is gone
- Whether another writer wrote a session's file as its live Pi tells it, also during a turn
- A warning notice when another writer appended to the file during a turn, logged before the turn's end event
- A step hook (`afterStep`) stored with a new session's setup under the same writer lock as a tool gate
- To each Pi process its own access to MCP servers with a sign-in through the connector relay, closed once that process is gone or failed to launch
- A turn start that asks its caller under the writer lock whether it is still wanted, and otherwise ends as a cancelled turn without a trace in the file
- One performance record per turn sent, from taking the message until Pi took the prompt, the start of a process included; a turn cancelled or failed before that is recorded with that outcome
- A turn whose start Pi itself refuses rejects `conflict` without a reason, after the turn ended failed

Invariants:
- A session runs one turn at a time: the check and the recording of the new turn are one synchronous step
- A turn the service starts holds the writer lock from before its marker until it ended
- The turn-starting listeners run before the last look for a cancel, so a cancel that comes while they work still ends the turn without Pi
- At a turn's end the listeners are told synchronously, then the session is announced, then the result resolves
- A turn stops running in the synchronous step that logs its end event, so a client that sees the event can send at once
- The end listeners must stay synchronous, so the next queued turn starts before the session reads as idle
- Only the release of the writer lock waits for a process's start-up, never the turn: a dialog asked during the start then belongs to the turn, and a cancelled turn ends at once
- The record of an idle append must not be awaited in the event observer: the lock may be held by a turn start that waits for Pi's next events
- A new hidden session is marked before its file is written, and a listing reads the marks after the catalogue's look, so it never shows as listed

State:
- Running turns, live Pi processes, each process's connector access and the service's notices, in memory
- The results of turns not resolved yet, kept past the moment a turn stops running until its session is announced, so whoever asks for the result in between waits too
- Each session's agent setup as a file in the state directory, never in the session file

Facts:
- A run Pi started by itself takes the writer lock only once its marker is read, when Pi is already writing: it is never refused for a Pi outside the service, but its writes are recorded as the service's own
- A live Pi that does not tell of outside writes within 5 seconds counts as having seen none, so a hanging one cannot block a deletion
- `writeThroughPi` takes the writer lock itself, so calling it inside that lock never finishes: a holder calls `writeThroughPiHoldingLock`, which also keeps the start-up rule
- A Pi whose start never finishes keeps the writer lock until its process ends, so closing it as idle waits too
- Transcripts come from the live conversation only while a turn runs, and the result of a turn that is already resolved is read the same way; an idle session is read from its file, so another writer's entries show at once
- The look for another writer's entries delays the turn's end event while it runs; a look that fails is logged to stderr and the turn ends
- A turn that cannot start for a reason other than an engine error rejects as unavailable, which tells a sender that the prompt may have arrived; hence a prompt Pi refused is turned into `conflict`
- A turn cancelled before it reached its Pi process ends interrupted, or failed when its start is refused meanwhile, and leaves nothing of its own in the file
- A process whose file got outside entries is closed before the next turn, and the new one loads the file
- A stdio server's key is copied into a process at its launch, so a replaced key closes the process before it is next written through; reading the key can fail that write
- A new session's file goes where Pi would put it, for a git worktree under its main checkout, so Pi's own list there shows it
- Deletion removes the session file before the setup, so a crash midway never leaves a session without its setup; marks and event log are not removed here
- A session whose last turn failed or has no end reads as failed
- A service stop waits until the end of a turn cut off by closing its process is logged
- The connector relay closes after all Pi processes on a service stop, since they end their MCP sessions through it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../../files.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/connectorLogins.ts`](../connectorLogins.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](../marks.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/connectorRelay.ts`](connectorRelay.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](search.ts.md)
- [`packages/harness-bridge/src/pi/service/sendOnce.ts`](sendOnce.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/waitingAsks.ts`](waitingAsks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Sessions`](#interface-Sessions) | class | ×19 | ×35 |  | `packages/harness-bridge/src/pi/service/sessions.ts:75-612` |
| [`RunningTurn`](#interface-RunningTurn) | type | ×2 | ×8 | A turn running in this service, from its `send` until it ended. | `packages/harness-bridge/src/pi/service/sessions.ts:50-56` |
| [`SESSION_FORMAT_VERSION`](#interface-SESSION_FORMAT_VERSION) | constant | ×1 | ×1 | The `version` Pi writes in a session file's header. | `packages/harness-bridge/src/pi/service/sessions.ts:42` |
| [`requireWorkspace`](#interface-requireWorkspace) | function | ×1 | ×1 | Rejects `invalid_input` unless `workspace` is the absolute path of a directory. | `packages/harness-bridge/src/pi/service/sessions.ts:630-633` |
| [`sessionFileName`](#interface-sessionFileName) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessions.ts:651-653` |

<a id="interface-Sessions"></a>

**`Sessions`** · `packages/harness-bridge/src/pi/service/sessions.ts:75-612` · class · ×19 files · ×35 uses

```ts
export class Sessions
```

<a id="interface-RunningTurn"></a>

**`RunningTurn`** · `packages/harness-bridge/src/pi/service/sessions.ts:50-56` · type · ×2 files · ×8 uses

```ts
export type RunningTurn
```

A turn running in this service, from its `send` until it ended.

<a id="interface-SESSION_FORMAT_VERSION"></a>

**`SESSION_FORMAT_VERSION`** · `packages/harness-bridge/src/pi/service/sessions.ts:42` · constant · ×1 files · ×1 uses

```ts
export const SESSION_FORMAT_VERSION
```

The `version` Pi writes in a session file's header.

<a id="interface-requireWorkspace"></a>

**`requireWorkspace`** · `packages/harness-bridge/src/pi/service/sessions.ts:630-633` · function · ×1 files · ×1 uses

```ts
export async function requireWorkspace(workspace: string): Promise<void>
```

Rejects `invalid_input` unless `workspace` is the absolute path of a directory.

<a id="interface-sessionFileName"></a>

**`sessionFileName`** · `packages/harness-bridge/src/pi/service/sessions.ts:651-653` · function · ×1 files · ×1 uses

```ts
export function sessionFileName(createdAt: string, id: SessionId): string
```
