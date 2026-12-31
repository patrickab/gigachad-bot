# `packages/harness-bridge/src/pi/service`

The background service that runs Pi agent sessions and serves them to applications over a local socket.

This service owns the Pi processes of the running sessions in a process of its own, by default detached, so sessions keep running when the application that started them goes away, unless a stop of that application's systemd unit ends all the unit's processes or the application asked for a service that ends with its process group. `server.ts` holds the shared basics (event log, writer lock, busy checks), `sessions.ts` the state of all sessions, and the features built on them are operation groups that `sessionMethods.ts` registers; their methods are declared in `wire/`.

Writer lock: a turn holds its session's lock from before its turn marker until it ended, so other writes wait or are sent through that turn's Pi process. The lock is not reentrant, so a caller that already holds it writes through the session's Pi process with `writeThroughPiHoldingLock` instead of calling `writeThroughPi`, which would take the lock again. Deleting a session first checks without the lock that no outside Pi holds it, asking the session's own Pi to tell a running turn's writes from another writer's, so a refused deletion leaves the turn running; it checks again under the lock. Event order: a live session takes Pi's events one at a time, and steps of other modules run between two of them, so what they read of the running turn holds until they are done. Turn end: once the live session's ending work is done, the end event is logged and the turn stops running in one synchronous step, end listeners start the next held message, the session is announced and only then the turn's result resolves. Injection and steering: `turnControl.ts` holds unread messages until Pi asks for steers between two model calls, and `injectedContext.ts` tracks each injection until Pi reports it read, delivering it again when the turn ended first; steers wait while an injection is unread.

A turn's message goes from turn control to the sessions, which take the lock, get a Pi process and send the turn; the live session turns Pi's events into transcript events, which the event log delivers at once and writes in the background. A message sent with a key of the caller's, to be sent at most once, goes from `sendOnce.ts` to the sessions instead: the key is written into the turn's marker, and that marker followed by the message in the session file is the only lasting record of it, so a repeat adds nothing, also after a restart, until a rewind drops the message. Where a client has to decide on a tool call or a finished step, Pi waits and `waitingAsks.ts` offers the ask by long poll until it is decided, its turn or process ends or the session is deleted. Agent setups, marks, tool gates, step hooks and the running turns are files in the state directory; waiting asks, pending messages, open dialogs and unread injections are memory and lost on a restart, after which `lifecycle.ts` ends the turns still recorded as running before any client is answered.

A crash can lose the events of the last moments, not a turn's end: a turn the service starts is recorded as running on disk before its marker reaches Pi, and `lifecycle.ts` removes that record only once the end event is stored, so a client may see an end twice.

## Boundaries

- The service writes a session file only inside that session's writer lock or through the Pi process that already has the session open
- The writer lock refuses a session that a Pi outside the service holds, except for callers that lock by bare session id or name a run already under way
- The server holds no session logic: session features register with it, never the other way round
- Programs that connect load nothing from here

## Where to change

- Add the handlers of a new operation group, declared in `wire/` first: `packages/harness-bridge/src/pi/service/sessionMethods.ts`
- Change when a turn starts, ends or counts as failed: `packages/harness-bridge/src/pi/service/lifecycle.ts`, `packages/harness-bridge/src/pi/service/liveSession.ts`, `packages/harness-bridge/src/pi/service/sessions.ts`
- Change what happens to messages and injected context when a turn ends or is interrupted: `packages/harness-bridge/src/pi/service/injectedContext.ts`, `packages/harness-bridge/src/pi/service/turnControl.ts`
- Change how a session open in a terminal Pi is detected and refused: `packages/harness-bridge/src/pi/service/outsideWriters.ts`, `packages/harness-bridge/src/pi/service/writerLock.ts`

## Parent

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`btw.ts`](service/btw.ts.md)                         | Asks a Pi session's model a side question with the session's whole context, without adding to its conversation. |
| [`checkpoints.ts`](service/checkpoints.ts.md)         | Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn. |
| [`commands.ts`](service/commands.ts.md)               | Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name. |
| [`connectorRelay.ts`](service/connectorRelay.ts.md)   | Lets agent sessions reach MCP servers that need a login without any session holding the login. |
| [`contextUsage.ts`](service/contextUsage.ts.md)       | Answers how full a session's context window is and what fills it, and announces changes. |
| [`dialogs.ts`](service/dialogs.ts.md)                 | Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers. |
| [`eventLog.ts`](service/eventLog.ts.md)               | Keeps the engine's events on disk and delivers them to clients, replaying from where they left off. |
| [`fork.ts`](service/fork.ts.md)                       | Creates a new session that continues a copy of an existing one, whole or up to a checkpoint. |
| [`images.ts`](service/images.ts.md)                   | Returns an image of a session's conversation by its id, and declares image support for messages. |
| [`injectedContext.ts`](service/injectedContext.ts.md) | Puts information from outside, such as a finished background process, into a running or idle session. |
| [`lifecycle.ts`](service/lifecycle.ts.md)             | Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service. |
| [`liveProgress.ts`](service/liveProgress.ts.md)       | Tells clients what a running Pi session is doing right now and shows the output of tools still running. |
| [`liveSession.ts`](service/liveSession.ts.md)         | Runs one session's Pi process: feeds it turns and turns its event stream into transcript events. |
| [`longPoll.ts`](service/longPoll.ts.md)               | The wait behind the Pi service's long polls: a poll sleeps until woken, at most ten seconds. |
| [`main.ts`](service/main.ts.md)                       | Starts the background service that runs Pi sessions, as a process of its own. |
| [`marks.ts`](service/marks.ts.md)                     | Archives and pins sessions, or takes the mark off again. |
| [`modelRequests.ts`](service/modelRequests.ts.md)     | Operation group of the Pi service that pages through the model requests of a session's current conversation. |
| [`modelSwitch.ts`](service/modelSwitch.ts.md)         | Changes a session's model and thinking level, also while a turn runs. |
| [`models.ts`](service/models.ts.md)                   | Knows which models Pi offers, with their context windows and thinking levels. |
| [`moveSession.ts`](service/moveSession.ts.md)         | Moves an idle session to another working folder, writable or read-only. |
| [`outsideWriters.ts`](service/outsideWriters.ts.md)   | Decides whether a Pi started outside the service, such as one in a terminal, has a session open. |
| [`recordedChange.ts`](service/recordedChange.ts.md)   | Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file. |
| [`rename.ts`](service/rename.ts.md)                   | Operation group of the Pi service that renames a session as Pi's own `/name` command does. |
| [`resourceUsage.ts`](service/resourceUsage.ts.md)     | Operation group of the Pi service that answers what a session's running Pi process and its children used. |
| [`search.ts`](service/search.ts.md)                   | Finds the sessions whose conversation contains a text, newest first. |
| [`sendOnce.ts`](service/sendOnce.ts.md)               | Sends a message to a Pi session at most once per caller's key, and answers which turn holds a key. |
| [`server.ts`](service/server.ts.md)                   | Serves the Pi service's clients over a local socket and gives session code its shared basics. |
| [`sessionDeletion.ts`](service/sessionDeletion.ts.md) | Deletes a session and what the service keeps for it, or only answers whether that deletion would be refused. |
| [`sessionFiles.ts`](service/sessionFiles.ts.md)       | Caches parsed session files so that long conversations are not read from disk again each time. |
| [`sessionMethods.ts`](service/sessionMethods.ts.md)   | Assembles the Pi service's session features and registers the methods clients can call. |
| [`sessions.ts`](service/sessions.ts.md)               | Holds the state of all Pi sessions: creates and lists them, runs their turns and owns their Pi processes. |
| [`setAgent.ts`](service/setAgent.ts.md)               | Replaces a session's agent setup, such as its prompt and tools, for the Pi processes started from then on. |
| [`stepHooks.ts`](service/stepHooks.ts.md)             | Holds an agent's run after each tool step until a connected client decides whether it continues or stops. |
| [`toolHooks.ts`](service/toolHooks.ts.md)             | Holds an agent's tool calls until a client allows or denies them. |
| [`turnControl.ts`](service/turnControl.ts.md)         | Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt. |
| [`visibility.ts`](service/visibility.ts.md)           | Offers the Pi service's method that changes whether an existing session is listed or hidden. |
| [`waitingAsks.ts`](service/waitingAsks.ts.md)         | Holds the questions a Pi process waits on for one kind of run hook until a client decides them. |
| [`writerLock.ts`](service/writerLock.ts.md)           | Makes those who write a session file under its lock take turns and refuses sessions open in another Pi. |

## Entry points

- [`packages/harness-bridge/src/pi/service/main.ts`](service/main.ts.md) — Pi service process, launched by the engine's client

## Imports from

- [`packages/harness-bridge/src/`](../../src.md)
- [`packages/harness-bridge/src/pi/`](../pi.md)
- [`packages/harness-bridge/src/pi/wire/`](wire.md)
- [`packages/harness-bridge/src/places/`](../places.md)

## Imported by

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OperationGroup`](service/sessionMethods.ts.md#interface-OperationGroup) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/sessionMethods.ts:42-45` |
| [`ServiceModule`](service/server.ts.md#interface-ServiceModule) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/server.ts:63` |

**`OperationGroup`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:42-45` · type · ×1 files · ×3 uses

```ts
export type OperationGroup
```

**`ServiceModule`** · `packages/harness-bridge/src/pi/service/server.ts:63` · type · ×1 files · ×2 uses

```ts
export type ServiceModule
```
