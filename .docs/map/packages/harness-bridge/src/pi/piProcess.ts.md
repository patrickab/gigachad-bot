# `packages/harness-bridge/src/pi/piProcess.ts`

One Pi process in RPC mode (`pi --mode rpc`): LF-delimited JSON commands on its stdin, responses and events on its…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRecord`](#interface-PiRecord) | type | ×7 | ×19 | A record Pi writes on stdout: an event, or a response to a command. | `packages/harness-bridge/src/pi/piProcess.ts:23` |
| [`PiProcess`](#interface-PiProcess) | class | ×2 | ×3 |  | `packages/harness-bridge/src/pi/piProcess.ts:31-159` |

<a id="interface-PiRecord"></a>

**`PiRecord`** · `packages/harness-bridge/src/pi/piProcess.ts:23` · type · ×7 files · ×19 uses

```ts
export type PiRecord
```

A record Pi writes on stdout: an event, or a response to a command.

<a id="interface-PiProcess"></a>

**`PiProcess`** · `packages/harness-bridge/src/pi/piProcess.ts:31-159` · class · ×2 files · ×3 uses

```ts
export class PiProcess
```
