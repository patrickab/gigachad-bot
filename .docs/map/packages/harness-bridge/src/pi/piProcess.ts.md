# `packages/harness-bridge/src/pi/piProcess.ts`

Runs one Pi process and talks to it: sends JSON commands, matches responses, passes on events, shuts it down.

The Pi service starts one such process per live session, and one to list models. It speaks Pi's RPC mode, one JSON record per line on stdin and stdout. It signals Pi's whole process group when Pi does not end by itself on closing or was killed by a signal.

Consumes:
- A launch description: command, arguments, environment and folder
- Pi's RPC mode, where a response repeats the id of its command

Provides:
- Requests that resolve with Pi's answer or reject with its error text or its exit
- Every other record as an event, in the order Pi wrote them
- A close that waits for Pi's own exit and signals the whole process group only when Pi still runs after a second

Invariants:
- Open requests are rejected only after stdout was drained or 500 ms passed since the exit, so a response written just before the exit still arrives

State:
- The child process, its open requests by id and the event listeners

Facts:
- For a read-only session the child is bwrap and Pi runs below it in the same group; when a signal kills the child, the rest of the group is killed, else that Pi would go on writing the session
- The process can exit before its stdout is read to the end, so the exit waits for stdout, at most 500 ms, as a grandchild may keep it open
- Closing ends stdin first, then sends SIGTERM and SIGKILL to the group, each only when the process still runs one second later
- Requests have no timeout of their own; only an answer or the exit settles them
- A command that cannot be started shows as an exit with code null, not as a thrown error
- Pi's stderr goes to the service's own stderr

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](service/liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRecord`](#interface-PiRecord) | type | ×9 | ×24 | A record Pi writes on stdout: an event, or a response to a command. | `packages/harness-bridge/src/pi/piProcess.ts:26` |
| [`PiProcess`](#interface-PiProcess) | class | ×2 | ×3 |  | `packages/harness-bridge/src/pi/piProcess.ts:34-163` |

<a id="interface-PiRecord"></a>

**`PiRecord`** · `packages/harness-bridge/src/pi/piProcess.ts:26` · type · ×9 files · ×24 uses

```ts
export type PiRecord
```

A record Pi writes on stdout: an event, or a response to a command.

<a id="interface-PiProcess"></a>

**`PiProcess`** · `packages/harness-bridge/src/pi/piProcess.ts:34-163` · class · ×2 files · ×3 uses

```ts
export class PiProcess
```
