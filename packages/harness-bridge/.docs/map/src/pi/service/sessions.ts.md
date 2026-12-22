# `src/pi/service/sessions.ts`

The Pi service's session state: create, list, transcript, turn start, removal and the hooks operation groups build on.

Owns the per-session running-turn map, the live-session (Pi process) map, notices, and the writer-lock entry points. Operation groups (commands, injectedContext, modelSwitch, setAgent, checkpoints) write idle sessions through `writeThroughPi`; fork and delete tell the catalogue of the files they add or remove through it.

Consumes:
- SessionCatalogue (session file facts, list, get, fileAdded, fileRemoved)
- marks.ts readMarks
- launch.ts sessionLaunchPaths (the session's launch directory, removed with the session) and ToolGate
- toolHooks.ts writeToolGate
- ServiceApi (withSessionWriter, appendEvent, stateDir, agentDir)
- LiveSession.start for each Pi process; LiveSession.startTurn's ended callback and inEventOrder for turn ends

Provides:
- Sessions.createSession(input): CreateSessionInput's optional toolGate (beforeTool) is written with the setup inside the same withSessionWriter, before the file is added and announced
- Sessions.writeThroughPi(id, write(live)): catalogue.get, then withSessionWriter(session on disk) around liveSessionHoldingFile(id); not_found for an unknown id, conflict/open_elsewhere when a Pi outside the service holds the file
- Sessions.sessionFileAdded(file): catalogue.fileAdded plus a session.updated announce; createSession and fork end with it
- Sessions.sessionFileRemoved(file): catalogue.fileRemoved
- Sessions.removeSession (sessionDeletion.ts): ends its Pi process, removes its file first, then its setup and launch directory, forgets its notices, calls onSessionDeleted listeners
- SESSION_FORMAT_VERSION (3) and sessionFileName(createdAt, id), shared by createSession and fork
- Sessions.conversationOf: the live Conversation only while a turn runs, else the file's active branch
- Sessions.sessionOnDisk(id) / sessionsOnDisk(): catalogue entries; the latter after one refresh, used by search
- setup file `<stateDir>/setups/<id>.json` (written by rename), read by liveSessionStarted via setupOf

Invariants:
- every write runs inside withSessionWriter; a turn holds the lock from before its marker until it ended
- a turn's end, on every path (settled, failed, refused, cancelled, process exit): removed from runningTurns and onTurnEnded listeners called synchronously, then session.updated appended, then RunningTurn.result resolves; so awaitTurn answers only after every event of the turn is in the event log
- the outside-entries notice of a turn is appended in its ended callback, before the turn stops running
- the ended callback given to LiveSession.startTurn never throws: LiveSession resolves the turn's end (which frees the writer lock) only after it returns; a failed outside-entries look and a failed announcement are logged to stderr instead
- a start Pi refuses waits for the live session's queued end (inEventOrder) before runTurn's catch ends the turn, so turn.ended is never logged after the result resolved
- a gated session's tool gate exists before the session is announced, so no Pi process of it starts ungated
- removeSession removes the file first, so a crash midway leaves unused state, never a session without its setup
- a live session's conversation follows a rewind (liveSession.ts re-reads the file at the rewind record), so conversationOf never shows abandoned turns
- nothing inside a live session's event order may await RunningTurn.result: the end announcement runs in event order, so it would deadlock

State:
- runningTurns, liveSessions, noticesBySession in memory
- <stateDir>/setups/<id>.json
- <stateDir>/tool-gates/<id>.json of gated sessions (written at create)

Facts:
- a failed end announcement or outside-entries look is logged with console.error and the turn's result still resolves

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/definition.ts`](../definition.ts.md)
- [`src/pi/files.ts`](../files.ts.md)
- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/launch.ts`](../launch.ts.md)
- [`src/pi/marks.ts`](../marks.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/models.ts`](models.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`src/pi/service/commands.ts`](commands.ts.md)
- [`src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`src/pi/service/fork.ts`](fork.ts.md)
- [`src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`src/pi/service/search.ts`](search.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Sessions`](#interface-Sessions) | class | ×12 | ×23 |  | `src/pi/service/sessions.ts:112-507` |
| [`CreateSessionInput`](#interface-CreateSessionInput) | type | ×2 | ×2 |  | `src/pi/service/sessions.ts:86-95` |
| [`ListOptions`](#interface-ListOptions) | type | ×2 | ×2 |  | `src/pi/service/sessions.ts:97` |
| [`RunningTurn`](#interface-RunningTurn) | type | ×1 | ×3 | A turn running in this service, from its `send` until it ended. | `src/pi/service/sessions.ts:100` |
| [`SESSION_FORMAT_VERSION`](#interface-SESSION_FORMAT_VERSION) | constant | ×1 | ×1 | The header `version` of the session files Pi 1.11 writes. | `src/pi/service/sessions.ts:80` |
| [`sessionFileName`](#interface-sessionFileName) | function | ×1 | ×1 | Pi's name of a session file: `&lt;timestamp, : . as ->_&lt;id>.jsonl`. | `src/pi/service/sessions.ts:540-542` |

<a id="interface-Sessions"></a>

**`Sessions`** · `src/pi/service/sessions.ts:112-507` · class · ×12 files · ×23 uses

```ts
export class Sessions
```

<a id="interface-CreateSessionInput"></a>

**`CreateSessionInput`** · `src/pi/service/sessions.ts:86-95` · type · ×2 files · ×2 uses

```ts
export type CreateSessionInput
```

<a id="interface-ListOptions"></a>

**`ListOptions`** · `src/pi/service/sessions.ts:97` · type · ×2 files · ×2 uses

```ts
export type ListOptions
```

<a id="interface-RunningTurn"></a>

**`RunningTurn`** · `src/pi/service/sessions.ts:100` · type · ×1 files · ×3 uses

```ts
export type RunningTurn
```

A turn running in this service, from its `send` until it ended.

<a id="interface-SESSION_FORMAT_VERSION"></a>

**`SESSION_FORMAT_VERSION`** · `src/pi/service/sessions.ts:80` · constant · ×1 files · ×1 uses

```ts
export const SESSION_FORMAT_VERSION
```

The header `version` of the session files Pi 1.11 writes.

<a id="interface-sessionFileName"></a>

**`sessionFileName`** · `src/pi/service/sessions.ts:540-542` · function · ×1 files · ×1 uses

```ts
export function sessionFileName(createdAt: string, id: SessionId): string
```

Pi's name of a session file: `<timestamp, : . as ->_<id>.jsonl`.
