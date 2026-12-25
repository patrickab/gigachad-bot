# `packages/harness-bridge/src/pi/service`

The background service that runs Pi agent sessions and serves them to applications over a local socket.

Pi is a coding agent whose running sessions each have a Pi process. This service owns those processes in a detached process of its own, so sessions keep running when the application that started them goes away, unless a stop of that application's systemd unit ends all the unit's processes, and a client that reconnects with the cursor of its last event gets the stored events it missed, or `cursor_expired` when the cursor is from before a removal of idle session logs. The harness-bridge client for Pi launches it and calls its methods; a second service for the same state directory gives way to the one that owns it, until that one's shutdown is complete.

The server holds the shared basics (an event log on disk, a writer lock per session), and each feature, such as forking, search or side questions, is an operation group that registers its methods there. A message that starts a turn goes through turn control, which holds what the agent has not read yet, to the shared session state, which takes the writer lock, gets a Pi process and sends the turn; a steer read during a running turn goes from turn control straight to the Pi process; the live session turns Pi's event stream into transcript events, which the event log stores and replays. Conversations are read from Pi's session files, or from the live session while a turn runs, and the event log keeps their items as events too; agent setups, archive and pin marks, tool gates and the list of running turns are files in the state directory, while pending messages, open dialogs and unread injected context are held in memory and lost on a restart. After a crash of the service, `lifecycle.ts` ends the turns recorded as running before any client is answered; a turn whose start never reached the session file gets no end event.

## Boundaries

- The service writes a session file only inside that session's writer lock or through the Pi process that already has the session open
- The writer lock is not reentrant; it refuses a session that a Pi outside the service holds, except for callers that lock by bare session id or name a run already under way
- Clients reach the service through the socket protocol, whose three core methods never change shape
- The server holds no session logic: session features register with it, never the other way round
- Only the Pi part of harness-bridge and its tests import from this directory

## Where to change

- Add a new session operation or capability: `packages/harness-bridge/src/pi/service/sessionMethods.ts`
- Change the shape of an existing method or message, which needs a protocol version raise: `packages/harness-bridge/src/pi/service/protocol.ts`
- Change when a turn starts, ends or counts as failed: `packages/harness-bridge/src/pi/service/lifecycle.ts`, `packages/harness-bridge/src/pi/service/liveSession.ts`, `packages/harness-bridge/src/pi/service/sessions.ts`
- Change what happens to messages and injected context when a turn ends or is interrupted: `packages/harness-bridge/src/pi/service/injectedContext.ts`, `packages/harness-bridge/src/pi/service/turnControl.ts`
- Change how a session open in a terminal Pi is detected and refused: `packages/harness-bridge/src/pi/service/outsideWriters.ts`, `packages/harness-bridge/src/pi/service/writerLock.ts`

## Parent

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`btw.ts`](service/btw.ts.md)                             | Asks a Pi session's model a side question with the session's whole context, without adding to its conversation. |
| [`checkpoints.ts`](service/checkpoints.ts.md)             | Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn. |
| [`commands.ts`](service/commands.ts.md)                   | Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name. |
| [`contextEdits.ts`](service/contextEdits.ts.md)           | Declares that Pi sessions report folded and pruned context as transcript items. |
| [`contextUsage.ts`](service/contextUsage.ts.md)           | Answers how full a session's context window is and what fills it, and announces changes. |
| [`dialogs.ts`](service/dialogs.ts.md)                     | Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers. |
| [`eventLog.ts`](service/eventLog.ts.md)                   | Stores the engine's events on disk and delivers them to clients, replaying from where they left off. |
| [`fork.ts`](service/fork.ts.md)                           | Creates a new session that continues a copy of an existing one, whole or up to a checkpoint. |
| [`images.ts`](service/images.ts.md)                       | Returns an image of a session's conversation by its id, and declares image support for messages. |
| [`injectedContext.ts`](service/injectedContext.ts.md)     | Puts information from outside, such as a finished background process, into a running or idle session. |
| [`lifecycle.ts`](service/lifecycle.ts.md)                 | Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service. |
| [`liveProgress.ts`](service/liveProgress.ts.md)           | Tells clients what a running Pi session is doing right now and shows the output of tools still running. |
| [`liveSession.ts`](service/liveSession.ts.md)             | Runs one session's Pi process: feeds it turns and turns its event stream into transcript events. |
| [`longPoll.ts`](service/longPoll.ts.md)                   | The wait of the service's long polls (`toolHooks.next`, `stepHooks.next`, `runUsage.next`): a poll waits until what it… |
| [`main.ts`](service/main.ts.md)                           | Starts the background service that runs Pi sessions, as a process of its own. |
| [`marks.ts`](service/marks.ts.md)                         | Archives and pins sessions, or takes the mark off again. |
| [`modelRequests.ts`](service/modelRequests.ts.md)         | Operation group of `modelRequests` (capability `modelRequests`): a page of the requests of the session's conversation… |
| [`modelSwitch.ts`](service/modelSwitch.ts.md)             | Changes a session's model and thinking level, also while a turn runs. |
| [`models.ts`](service/models.ts.md)                       | Knows which models Pi offers, with their context windows and thinking levels. |
| [`moveSession.ts`](service/moveSession.ts.md)             | Moves an idle session to another working folder, writable or read-only. |
| [`outsideWriters.ts`](service/outsideWriters.ts.md)       | Decides whether a Pi started outside the service, such as one in a terminal, has a session open. |
| [`paths.ts`](service/paths.ts.md)                         | Names where the Pi service keeps its state, log and socket. |
| [`protocol.ts`](service/protocol.ts.md)                   | Defines the messages the Pi service and its clients exchange over their socket. |
| [`recordedChange.ts`](service/recordedChange.ts.md)       | Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file. |
| [`rename.ts`](service/rename.ts.md)                       | Operation group of a session's name: `rename` (capability `rename`). |
| [`resourceUsage.ts`](service/resourceUsage.ts.md)         | Operation group of `resourceUsage` (capability `resourceUsage`): what a session's running Pi process and the processes… |
| [`runUsage.ts`](service/runUsage.ts.md)                   | Reports the tokens and cost of a running turn while it runs. |
| [`search.ts`](service/search.ts.md)                       | Finds the sessions whose conversation contains a text, newest first. |
| [`server.ts`](service/server.ts.md)                       | Serves the Pi service's clients over a local socket and gives session code its shared basics. |
| [`sessionDeletion.ts`](service/sessionDeletion.ts.md)     | Deletes a session and what the service keeps for it, except its earlier events in the overall stream. |
| [`sessionFiles.ts`](service/sessionFiles.ts.md)           | Caches parsed session files so that long conversations are not read from disk again each time. |
| [`sessionMethods.ts`](service/sessionMethods.ts.md)       | Assembles the Pi service's session features and registers the methods clients can call. |
| [`sessions.ts`](service/sessions.ts.md)                   | Holds the state of all Pi sessions: creates and lists them, runs their turns and owns their Pi processes. |
| [`setAgent.ts`](service/setAgent.ts.md)                   | Replaces a session's agent setup, such as its prompt and tools, for the Pi processes started from then on. |
| [`sourceFingerprint.ts`](service/sourceFingerprint.ts.md) | Computes a fingerprint of the Pi service's source files, by which a service running old code is recognised. |
| [`stepHooks.ts`](service/stepHooks.ts.md)                 | Operation group of `RunHooks.afterStep` (capability `stepHooks`): which sessions have the hook, and the steps their Pi… |
| [`structuredOutput.ts`](service/structuredOutput.ts.md)   | Declares that Pi sessions can answer a message in a requested output schema. |
| [`toolHooks.ts`](service/toolHooks.ts.md)                 | Holds an agent's tool calls until a client allows or denies them. |
| [`toolLimit.ts`](service/toolLimit.ts.md)                 | Operation group of `AgentDefinition.toolLimit` (capability `toolLimit`): the limit is part of the stored setup, which… |
| [`turnControl.ts`](service/turnControl.ts.md)             | Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt. |
| [`usageMeters.ts`](service/usageMeters.ts.md)             | Answers the question for subscription usage meters: plain Pi has none. |
| [`writerLock.ts`](service/writerLock.ts.md)               | Makes those who write a session file under its lock take turns and refuses sessions open in another Pi. |

## Entry points

- [`packages/harness-bridge/src/pi/service/main.ts`](service/main.ts.md) — Pi service process, launched detached by the engine's client

## Imports from

- [`packages/harness-bridge/src/`](../../src.md)
- [`packages/harness-bridge/src/pi/`](../pi.md)
- [`packages/harness-bridge/src/places/`](../places.md)

## Imported by

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineSplitter`](service/protocol.ts.md#interface-LineSplitter) | class | ×2 | ×2 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/service/protocol.ts:129-138` |
| [`SESSION_METHODS`](service/protocol.ts.md#interface-SESSION_METHODS) | constant | ×2 | ×6 | The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name,… | `packages/harness-bridge/src/pi/service/protocol.ts:42-50` |
| [`STEP_HOOK_METHODS`](service/stepHooks.ts.md#interface-STEP_HOOK_METHODS) | constant | ×2 | ×4 | The service methods `runHooks.ts` calls for `afterStep`. | `packages/harness-bridge/src/pi/service/stepHooks.ts:35-40` |
| [`isInside`](service/paths.ts.md#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/service/paths.ts:45-49` |
| [`ArchiveInput`](service/marks.ts.md#interface-ArchiveInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:18` |
| [`BTW_METHODS`](service/btw.ts.md#interface-BTW_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/btw.ts:24` |
| [`BtwInput`](service/btw.ts.md#interface-BtwInput) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/btw.ts:26` |
| [`CHECKPOINT_METHODS`](service/checkpoints.ts.md#interface-CHECKPOINT_METHODS) | constant | ×1 | ×3 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/checkpoints.ts:35-39` |
| [`COMMAND_METHODS`](service/commands.ts.md#interface-COMMAND_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`. | `packages/harness-bridge/src/pi/service/commands.ts:25-28` |
| [`CONTEXT_USAGE_METHODS`](service/contextUsage.ts.md#interface-CONTEXT_USAGE_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; input `{ id }`. | `packages/harness-bridge/src/pi/service/contextUsage.ts:34-37` |
| [`CORE_METHODS`](service/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/protocol.ts:29-36` |
| [`CheckpointsInput`](service/checkpoints.ts.md#interface-CheckpointsInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:41` |
| [`ClientFrame`](service/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:71-74` |
| [`CreateSessionInput`](service/sessions.ts.md#interface-CreateSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessions.ts:105-116` |
| [`DIALOG_METHODS`](service/dialogs.ts.md#interface-DIALOG_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. | `packages/harness-bridge/src/pi/service/dialogs.ts:43-46` |
| [`DeleteSessionInput`](service/sessionDeletion.ts.md#interface-DeleteSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:24` |
| [`EventScope`](service/eventLog.ts.md#interface-EventScope) | type | ×1 | ×4 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:45` |
| [`FORK_METHODS`](service/fork.ts.md#interface-FORK_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/fork.ts:30-32` |
| [`ForkInput`](service/fork.ts.md#interface-ForkInput) | type | ×1 | ×1 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/service/fork.ts:35` |
| [`IMAGE_METHODS`](service/images.ts.md#interface-IMAGE_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`). | `packages/harness-bridge/src/pi/service/images.ts:14-16` |
| [`INJECTED_CONTEXT_METHODS`](service/injectedContext.ts.md#interface-INJECTED_CONTEXT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. | `packages/harness-bridge/src/pi/service/injectedContext.ts:45-47` |
| [`ListOptions`](service/sessions.ts.md#interface-ListOptions) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessions.ts:118` |
| [`MARK_METHODS`](service/marks.ts.md#interface-MARK_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/marks.ts:13-16` |
| [`MODEL_REQUEST_METHODS`](service/modelRequests.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, cursor?, limit? }`. | `packages/harness-bridge/src/pi/service/modelRequests.ts:11-13` |
| [`MODEL_SWITCH_METHODS`](service/modelSwitch.ts.md#interface-MODEL_SWITCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. | `packages/harness-bridge/src/pi/service/modelSwitch.ts:22-24` |
| [`MOVE_SESSION_METHODS`](service/moveSession.ts.md#interface-MOVE_SESSION_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operation `moveSession`, without and with `readOnly`. | `packages/harness-bridge/src/pi/service/moveSession.ts:26-29` |
| [`MoveSessionInput`](service/moveSession.ts.md#interface-MoveSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/moveSession.ts:31` |
| [`PI_BARE_CAPABILITIES`](service/sessionMethods.ts.md#interface-PI_BARE_CAPABILITIES) | constant | ×1 | ×1 | The capabilities of `pi-bare` as the built-in operation groups declare them. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:99` |
| [`PROTOCOL_VERSION`](service/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/service/protocol.ts:27` |
| [`PendingInput`](service/turnControl.ts.md#interface-PendingInput) | type | ×1 | ×2 | `message`: the id of a pending message. | `packages/harness-bridge/src/pi/service/turnControl.ts:89` |
| [`PinInput`](service/marks.ts.md#interface-PinInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:20` |
| [`RENAME_METHODS`](service/rename.ts.md#interface-RENAME_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/rename.ts:13-15` |
| [`RESOURCE_USAGE_METHODS`](service/resourceUsage.ts.md#interface-RESOURCE_USAGE_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id }`. | `packages/harness-bridge/src/pi/service/resourceUsage.ts:10-12` |
| [`RUN_USAGE_METHODS`](service/runUsage.ts.md#interface-RUN_USAGE_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:34` |
| [`RemoveTurnInput`](service/checkpoints.ts.md#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:45` |
| [`RenameInput`](service/rename.ts.md#interface-RenameInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/rename.ts:17` |
| [`RewindInput`](service/checkpoints.ts.md#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:43` |
| [`RunUsagePoll`](service/runUsage.ts.md#interface-RunUsagePoll) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:42-47` |
| [`RunUsageQuery`](service/runUsage.ts.md#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `packages/harness-bridge/src/pi/service/runUsage.ts:37` |
| [`RunUsageReport`](service/runUsage.ts.md#interface-RunUsageReport) | type | ×1 | ×1 | The latest usage update of a session's turns. | `packages/harness-bridge/src/pi/service/runUsage.ts:40` |
| [`SEARCH_METHODS`](service/search.ts.md#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/search.ts:39-41` |
| [`SESSION_DELETION_METHODS`](service/sessionDeletion.ts.md#interface-SESSION_DELETION_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:20-22` |
| [`SET_AGENT_METHODS`](service/setAgent.ts.md#interface-SET_AGENT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, agent }`. | `packages/harness-bridge/src/pi/service/setAgent.ts:26-28` |
| [`SearchInput`](service/search.ts.md#interface-SearchInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:43` |
| [`SendInput`](service/turnControl.ts.md#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:80-86` |
| [`ServiceFrame`](service/protocol.ts.md#interface-ServiceFrame) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/protocol.ts:76-79` |
| [`ServiceInfo`](service/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×4 |  | `packages/harness-bridge/src/pi/service/protocol.ts:52-60` |
| [`ServiceLaunch`](service/server.ts.md#interface-ServiceLaunch) | type | ×1 | ×6 | How a client starts a service: its settings plus what tests add. | `packages/harness-bridge/src/pi/service/server.ts:52-60` |
| [`ServicePaths`](service/paths.ts.md#interface-ServicePaths) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/paths.ts:17-26` |
| [`TOOL_HOOK_METHODS`](service/toolHooks.ts.md#interface-TOOL_HOOK_METHODS) | constant | ×1 | ×3 | The service methods `runHooks.ts` calls for `beforeTool`. | `packages/harness-bridge/src/pi/service/toolHooks.ts:51-55` |
| [`TOOL_LIMIT_METHODS`](service/toolLimit.ts.md#interface-TOOL_LIMIT_METHODS) | constant | ×1 | ×2 | `createSession` and `setAgent` of a definition with a `toolLimit`; inputs and outputs as without one. | `packages/harness-bridge/src/pi/service/toolLimit.ts:11-14` |
| [`TURN_CONTROL_METHODS`](service/turnControl.ts.md#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×7 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `packages/harness-bridge/src/pi/service/turnControl.ts:66-74` |
| [`USAGE_METER_METHODS`](service/usageMeters.ts.md#interface-USAGE_METER_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/usageMeters.ts:12-14` |
| [`UsageInput`](service/usageMeters.ts.md#interface-UsageInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/usageMeters.ts:16` |
| [`WireHarness`](service/sessionMethods.ts.md#interface-WireHarness) | type | ×1 | ×1 | A harness as it crosses the wire: its capabilities as an array. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:102` |
| [`decodeEngineError`](service/protocol.ts.md#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:119-123` |
| [`decodeFrameOrNull`](service/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/service/protocol.ts:88-95` |
| [`defaultStateDir`](service/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/service/paths.ts:29-31` |
| [`encodeFrame`](service/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:83-85` |
| [`loadExtraModules`](service/sessionMethods.ts.md#interface-loadExtraModules) | function | ×1 | ×1 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:114-123` |
| [`readSourceFingerprint`](service/sourceFingerprint.ts.md#interface-readSourceFingerprint) | function | ×1 | ×1 | Reads the sources anew at each call; throws when one cannot be read. | `packages/harness-bridge/src/pi/service/sourceFingerprint.ts:15-24` |
| [`servedMethods`](service/sessionMethods.ts.md#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:108-111` |
| [`servicePaths`](service/paths.ts.md#interface-servicePaths) | function | ×1 | ×4 |  | `packages/harness-bridge/src/pi/service/paths.ts:33-42` |

**`LineSplitter`** · `packages/harness-bridge/src/pi/service/protocol.ts:129-138` · class · ×2 files · ×2 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.
- Only the new chunk is searched: searching the held part again would cost the square of a line's length

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/service/protocol.ts:42-50` · constant · ×2 files · ×6 uses

```ts
export const SESSION_METHODS
```

The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name,
besides `currentCursor`, which no `Engine` operation offers.

**`STEP_HOOK_METHODS`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:35-40` · constant · ×2 files · ×4 uses

```ts
export const STEP_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `afterStep`.

**`isInside`** · `packages/harness-bridge/src/pi/service/paths.ts:45-49` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

**`ArchiveInput`** · `packages/harness-bridge/src/pi/service/marks.ts:18` · type · ×1 files · ×1 uses

```ts
export type ArchiveInput
```

**`BTW_METHODS`** · `packages/harness-bridge/src/pi/service/btw.ts:24` · constant · ×1 files · ×1 uses

```ts
export const BTW_METHODS
```

The service method of the `Engine` operation of the same name.

**`BtwInput`** · `packages/harness-bridge/src/pi/service/btw.ts:26` · type · ×1 files · ×2 uses

```ts
export type BtwInput
```

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:35-39` · constant · ×1 files · ×3 uses

```ts
export const CHECKPOINT_METHODS
```

The service methods of the `Engine` operations of the same name.

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/service/commands.ts:25-28` · constant · ×1 files · ×2 uses

```ts
export const COMMAND_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`.

**`CONTEXT_USAGE_METHODS`** · `packages/harness-bridge/src/pi/service/contextUsage.ts:34-37` · constant · ×1 files · ×2 uses

```ts
export const CONTEXT_USAGE_METHODS
```

The service methods of the `Engine` operations of the same name; input `{ id }`.

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/service/protocol.ts:29-36` · constant · ×1 files · ×3 uses

```ts
export const CORE_METHODS
```

**`CheckpointsInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:41` · type · ×1 files · ×1 uses

```ts
export type CheckpointsInput
```

**`ClientFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:71-74` · type · ×1 files · ×1 uses

```ts
export type ClientFrame
```

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/service/sessions.ts:105-116` · type · ×1 files · ×1 uses

```ts
export type CreateSessionInput
```

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/service/dialogs.ts:43-46` · constant · ×1 files · ×2 uses

```ts
export const DIALOG_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`.

**`DeleteSessionInput`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:24` · type · ×1 files · ×1 uses

```ts
export type DeleteSessionInput
```

**`EventScope`** · `packages/harness-bridge/src/pi/service/eventLog.ts:45` · type · ×1 files · ×4 uses

```ts
export type EventScope
```

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/service/fork.ts:30-32` · constant · ×1 files · ×1 uses

```ts
export const FORK_METHODS
```

The service method of the `Engine` operation of the same name.

**`ForkInput`** · `packages/harness-bridge/src/pi/service/fork.ts:35` · type · ×1 files · ×1 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/service/images.ts:14-16` · constant · ×1 files · ×1 uses

```ts
export const IMAGE_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`).

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:45-47` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`.

**`ListOptions`** · `packages/harness-bridge/src/pi/service/sessions.ts:118` · type · ×1 files · ×1 uses

```ts
export type ListOptions
```

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/service/marks.ts:13-16` · constant · ×1 files · ×2 uses

```ts
export const MARK_METHODS
```

The service methods of the `Engine` operations of the same name.

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/service/modelRequests.ts:11-13` · constant · ×1 files · ×1 uses

```ts
export const MODEL_REQUEST_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, cursor?, limit? }`.

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:22-24` · constant · ×1 files · ×1 uses

```ts
export const MODEL_SWITCH_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`.

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/service/moveSession.ts:26-29` · constant · ×1 files · ×2 uses

```ts
export const MOVE_SESSION_METHODS
```

The service methods of the `Engine` operation `moveSession`, without and with `readOnly`.

**`MoveSessionInput`** · `packages/harness-bridge/src/pi/service/moveSession.ts:31` · type · ×1 files · ×1 uses

```ts
export type MoveSessionInput
```

**`PI_BARE_CAPABILITIES`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:99` · constant · ×1 files · ×1 uses

```ts
export const PI_BARE_CAPABILITIES: readonly Capability[]
```

The capabilities of `pi-bare` as the built-in operation groups declare them.

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/service/protocol.ts:27` · constant · ×1 files · ×1 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new
method needs no raise.

**`PendingInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:89` · type · ×1 files · ×2 uses

```ts
export type PendingInput
```

`message`: the id of a pending message.

**`PinInput`** · `packages/harness-bridge/src/pi/service/marks.ts:20` · type · ×1 files · ×1 uses

```ts
export type PinInput
```

**`RENAME_METHODS`** · `packages/harness-bridge/src/pi/service/rename.ts:13-15` · constant · ×1 files · ×1 uses

```ts
export const RENAME_METHODS
```

The service method of the `Engine` operation of the same name.

**`RESOURCE_USAGE_METHODS`** · `packages/harness-bridge/src/pi/service/resourceUsage.ts:10-12` · constant · ×1 files · ×1 uses

```ts
export const RESOURCE_USAGE_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id }`.

**`RUN_USAGE_METHODS`** · `packages/harness-bridge/src/pi/service/runUsage.ts:34` · constant · ×1 files · ×1 uses

```ts
export const RUN_USAGE_METHODS
```

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:45` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

**`RenameInput`** · `packages/harness-bridge/src/pi/service/rename.ts:17` · type · ×1 files · ×1 uses

```ts
export type RenameInput
```

**`RewindInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:43` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

**`RunUsagePoll`** · `packages/harness-bridge/src/pi/service/runUsage.ts:42-47` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

**`RunUsageQuery`** · `packages/harness-bridge/src/pi/service/runUsage.ts:37` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

**`RunUsageReport`** · `packages/harness-bridge/src/pi/service/runUsage.ts:40` · type · ×1 files · ×1 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/service/search.ts:39-41` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SESSION_DELETION_METHODS
```

The service method of the `Engine` operation of the same name.

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/service/setAgent.ts:26-28` · constant · ×1 files · ×1 uses

```ts
export const SET_AGENT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, agent }`.

**`SearchInput`** · `packages/harness-bridge/src/pi/service/search.ts:43` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

**`SendInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:80-86` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

**`ServiceFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:76-79` · type · ×1 files · ×2 uses

```ts
export type ServiceFrame
```

**`ServiceInfo`** · `packages/harness-bridge/src/pi/service/protocol.ts:52-60` · type · ×1 files · ×4 uses

```ts
export type ServiceInfo
```

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/service/server.ts:52-60` · type · ×1 files · ×6 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

**`ServicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:17-26` · type · ×1 files · ×2 uses

```ts
export type ServicePaths
```

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:51-55` · constant · ×1 files · ×3 uses

```ts
export const TOOL_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `beforeTool`.

**`TOOL_LIMIT_METHODS`** · `packages/harness-bridge/src/pi/service/toolLimit.ts:11-14` · constant · ×1 files · ×2 uses

```ts
export const TOOL_LIMIT_METHODS
```

`createSession` and `setAgent` of a definition with a `toolLimit`; inputs and outputs as without one.

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/service/turnControl.ts:66-74` · constant · ×1 files · ×7 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

**`USAGE_METER_METHODS`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:12-14` · constant · ×1 files · ×1 uses

```ts
export const USAGE_METER_METHODS
```

The service method of the `Engine` operation of the same name.

**`UsageInput`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:16` · type · ×1 files · ×1 uses

```ts
export type UsageInput
```

**`WireHarness`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:102` · type · ×1 files · ×1 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.

**`decodeEngineError`** · `packages/harness-bridge/src/pi/service/protocol.ts:119-123` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/service/protocol.ts:88-95` · function · ×1 files · ×1 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`defaultStateDir`** · `packages/harness-bridge/src/pi/service/paths.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.

**`encodeFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:83-85` · function · ×1 files · ×1 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`loadExtraModules`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:114-123` · function · ×1 files · ×1 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

**`readSourceFingerprint`** · `packages/harness-bridge/src/pi/service/sourceFingerprint.ts:15-24` · function · ×1 files · ×1 uses

```ts
export function readSourceFingerprint(extraModules: readonly string[] = []): string
```

Reads the sources anew at each call; throws when one cannot be read.

**`servedMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:108-111` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

**`servicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:33-42` · function · ×1 files · ×4 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
