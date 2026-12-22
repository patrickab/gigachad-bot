# `src/pi/piProcess.ts`

The engine's own client for one `pi --mode rpc` child: spawn, id-correlated requests, raw events, group shutdown.

Spawns Pi from a launch description (any command and argv, exact environment, cwd) in its own process group, frames stdout as LF-delimited JSON, correlates responses by id and hands every other record to listeners. It exists so the service can run the installed `pi` binary or `bun fakePi.ts` through one configurable command, detect a crashed process and kill the whole tool tree.

Consumes:
- PiLaunch from launch.ts (command, args, env, cwd)
- LineSplitter from service/protocol.ts
- Pi's RPC wire: command records with an id, `response` records with `success`/`data`/`error`, events, `extension_ui_response` written without an id

Provides:
- PiProcess.start, request, send (raw record, no response awaited), onEvent, close, exited, pid, isRunning
- PiRecord: the open record shape every Pi wire record is read as

Invariants:
- The child is spawned `detached: true`, so its pid leads a process group that close() signals as a whole (SIGTERM then SIGKILL after 1 s grace each)
- close() ends stdin first (Pi's orderly shutdown), then escalates
- A response without a matching pending id is passed to the event listeners
- `exited` resolves only after the child's `exit` and stdout's close, at most STDOUT_DRAIN_MS (500 ms) later, so every record written before the exit is handed on; a grandchild holding stdout open cannot hang it
- Between exit and that resolution isRunning is false and new requests reject at once; open requests are rejected only when `exited` resolves, so an already written response still arrives
- No request timeout and no stdin backpressure handling; a request on a living but silent Pi stays pending

Facts:
- stderr is inherited (goes to the service's own stderr)
- Used by liveSession.ts and models.ts

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/launch.ts`](launch.ts.md)
- [`src/pi/service/protocol.ts`](service/protocol.ts.md)

## Imported by

- [`src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`src/pi/service/models.ts`](service/models.ts.md)
- [`src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](service/turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRecord`](#interface-PiRecord) | type | ×7 | ×19 | A record Pi writes on stdout: an event, or a response to a command. | `src/pi/piProcess.ts:23` |
| [`PiProcess`](#interface-PiProcess) | class | ×2 | ×3 |  | `src/pi/piProcess.ts:31-159` |

<a id="interface-PiRecord"></a>

**`PiRecord`** · `src/pi/piProcess.ts:23` · type · ×7 files · ×19 uses

```ts
export type PiRecord
```

A record Pi writes on stdout: an event, or a response to a command.

<a id="interface-PiProcess"></a>

**`PiProcess`** · `src/pi/piProcess.ts:31-159` · class · ×2 files · ×3 uses

```ts
export class PiProcess
```
