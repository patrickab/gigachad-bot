# `packages/harness-bridge/src/pi/service`

The background service that runs Pi agent sessions and serves them to applications over a local socket.

Pi is a coding agent whose running sessions each have a Pi process. This service owns those processes in a process of its own, by default detached, so sessions keep running when the application that started them goes away, unless a stop of that application's systemd unit ends all the unit's processes or the application asked for a service that ends with its process group, and a client that reconnects with the cursor of its last event gets the stored events it missed, or `cursor_expired` when the cursor is from before a removal of idle session logs. The harness-bridge client for Pi launches it and calls its methods; a second service for the same state directory gives way to the one that owns it, until that one's shutdown is complete.

The server holds the shared basics (an event log on disk, a writer lock per session), and each feature, such as forking, search or side questions, is an operation group that registers the handlers of its methods there; the methods themselves are declared in the sibling directory `wire/`. A message that starts a turn goes through turn control, which holds what the agent has not read yet, to the shared session state, which takes the writer lock, gets a Pi process and sends the turn; a message with a key of the caller instead goes through `sendOnce.ts` to that state and is sent at most once per key, as the session file records; a steer read during a running turn goes from turn control straight to the Pi process; the live session turns Pi's event stream into transcript events, which the event log stores and replays. Conversations are read from Pi's session files, or from the live session while a turn runs, and the event log keeps their items as events too; agent setups, archive and pin marks, tool gates and the list of running turns are files in the state directory, while pending messages, open dialogs and unread injected context are held in memory and lost on a restart. MCP servers over http that need a login are reached through `connectorRelay.ts`, a loopback server that adds the login to each request; every Pi process gets a token of its own for it, which ends with the process. After a crash of the service, `lifecycle.ts` ends the turns recorded as running before any client is answered; a turn whose start never reached the session file gets no end event.

## Boundaries

- The service writes a session file only inside that session's writer lock or through the Pi process that already has the session open
- The writer lock is not reentrant; it refuses a session that a Pi outside the service holds, except for callers that lock by bare session id or name a run already under way
- Clients reach the service through the socket protocol, whose three core methods never change shape
- The server holds no session logic: session features register with it, never the other way round
- Programs that connect load nothing from here; outside this directory only the loader of extra modules (types) and tests import it

## Where to change

- Add the handlers of a new operation group, declared in `wire/` first: `packages/harness-bridge/src/pi/service/sessionMethods.ts`
- Change when a turn starts, ends or counts as failed: `packages/harness-bridge/src/pi/service/lifecycle.ts`, `packages/harness-bridge/src/pi/service/liveSession.ts`, `packages/harness-bridge/src/pi/service/sessions.ts`
- Change what happens to messages and injected context when a turn ends or is interrupted: `packages/harness-bridge/src/pi/service/injectedContext.ts`, `packages/harness-bridge/src/pi/service/turnControl.ts`
- Change how a session open in a terminal Pi is detected and refused: `packages/harness-bridge/src/pi/service/outsideWriters.ts`, `packages/harness-bridge/src/pi/service/writerLock.ts`

## Parent

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`btw.ts`](service/btw.ts.md)                           | Asks a Pi session's model a side question with the session's whole context, without adding to its conversation. |
| [`checkpoints.ts`](service/checkpoints.ts.md)           | Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn. |
| [`commands.ts`](service/commands.ts.md)                 | Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name. |
| [`connectorRelay.ts`](service/connectorRelay.ts.md)     | The connector relay of the Pi service: one loopback HTTP server through which sessions reach every MCP server with a… |
| [`contextEdits.ts`](service/contextEdits.ts.md)         | Declares that Pi sessions report folded and pruned context as transcript items. |
| [`contextUsage.ts`](service/contextUsage.ts.md)         | Answers how full a session's context window is and what fills it, and announces changes. |
| [`dialogs.ts`](service/dialogs.ts.md)                   | Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers. |
| [`eventLog.ts`](service/eventLog.ts.md)                 | Stores the engine's events on disk and delivers them to clients, replaying from where they left off. |
| [`fork.ts`](service/fork.ts.md)                         | Creates a new session that continues a copy of an existing one, whole or up to a checkpoint. |
| [`images.ts`](service/images.ts.md)                     | Returns an image of a session's conversation by its id, and declares image support for messages. |
| [`injectedContext.ts`](service/injectedContext.ts.md)   | Puts information from outside, such as a finished background process, into a running or idle session. |
| [`lifecycle.ts`](service/lifecycle.ts.md)               | Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service. |
| [`liveProgress.ts`](service/liveProgress.ts.md)         | Tells clients what a running Pi session is doing right now and shows the output of tools still running. |
| [`liveSession.ts`](service/liveSession.ts.md)           | Runs one session's Pi process: feeds it turns and turns its event stream into transcript events. |
| [`longPoll.ts`](service/longPoll.ts.md)                 | The wait behind the Pi service's long polls: a poll sleeps until woken, at most ten seconds. |
| [`main.ts`](service/main.ts.md)                         | Starts the background service that runs Pi sessions, as a process of its own. |
| [`marks.ts`](service/marks.ts.md)                       | Archives and pins sessions, or takes the mark off again. |
| [`modelRequests.ts`](service/modelRequests.ts.md)       | Operation group of `modelRequests` (capability `modelRequests`): a page of the requests of the session's conversation… |
| [`modelSwitch.ts`](service/modelSwitch.ts.md)           | Changes a session's model and thinking level, also while a turn runs. |
| [`models.ts`](service/models.ts.md)                     | Knows which models Pi offers, with their context windows and thinking levels. |
| [`moveSession.ts`](service/moveSession.ts.md)           | Moves an idle session to another working folder, writable or read-only. |
| [`outsideWriters.ts`](service/outsideWriters.ts.md)     | Decides whether a Pi started outside the service, such as one in a terminal, has a session open. |
| [`recordedChange.ts`](service/recordedChange.ts.md)     | Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file. |
| [`rename.ts`](service/rename.ts.md)                     | Operation group of a session's name: `rename` (capability `rename`). |
| [`resourceUsage.ts`](service/resourceUsage.ts.md)       | Operation group of `resourceUsage` (capability `resourceUsage`): what a session's running Pi process and the processes… |
| [`runUsage.ts`](service/runUsage.ts.md)                 | Reports the tokens and cost of a running turn while it runs. |
| [`search.ts`](service/search.ts.md)                     | Finds the sessions whose conversation contains a text, newest first. |
| [`server.ts`](service/server.ts.md)                     | Serves the Pi service's clients over a local socket and gives session code its shared basics. |
| [`sessionDeletion.ts`](service/sessionDeletion.ts.md)   | Deletes a session and what the service keeps for it, except its earlier events in the overall stream. |
| [`sessionFiles.ts`](service/sessionFiles.ts.md)         | Caches parsed session files so that long conversations are not read from disk again each time. |
| [`sessionMethods.ts`](service/sessionMethods.ts.md)     | Assembles the Pi service's session features and registers the methods clients can call. |
| [`sessions.ts`](service/sessions.ts.md)                 | Holds the state of all Pi sessions: creates and lists them, runs their turns and owns their Pi processes. |
| [`setAgent.ts`](service/setAgent.ts.md)                 | Replaces a session's agent setup, such as its prompt and tools, for the Pi processes started from then on. |
| [`stepHooks.ts`](service/stepHooks.ts.md)               | Holds an agent's run after each tool step until a connected client decides whether it continues or stops. |
| [`structuredOutput.ts`](service/structuredOutput.ts.md) | Declares that Pi sessions can answer a message in a requested output schema. |
| [`toolHooks.ts`](service/toolHooks.ts.md)               | Holds an agent's tool calls until a client allows or denies them. |
| [`toolLimit.ts`](service/toolLimit.ts.md)               | Operation group of a definition's tool limits, `AgentDefinition.toolLimit` (capability `toolLimit`) and… |
| [`turnControl.ts`](service/turnControl.ts.md)           | Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt. |
| [`visibility.ts`](service/visibility.ts.md)             | Operation group of a session's visibility (capability `visibility`): the calls that bring one into the service. |
| [`writerLock.ts`](service/writerLock.ts.md)             | Makes those who write a session file under its lock take turns and refuses sessions open in another Pi. |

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
| [`OperationGroup`](service/sessionMethods.ts.md#interface-OperationGroup) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/sessionMethods.ts:54-57` |
| [`ServiceModule`](service/server.ts.md#interface-ServiceModule) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/server.ts:74` |

**`OperationGroup`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:54-57` · type · ×1 files · ×3 uses

```ts
export type OperationGroup
```

**`ServiceModule`** · `packages/harness-bridge/src/pi/service/server.ts:74` · type · ×1 files · ×2 uses

```ts
export type ServiceModule
```
