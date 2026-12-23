# `packages/harness-bridge/src/pi/engine.ts`

The Engine of the Pi engine: every operation is one named call to the Pi service over a connection.

Thin delegation to service methods grouped by operation group; run hooks are this connection's. send joins the message's text parts into Pi's prompt and passes images and output schema through.

Consumes:
- ServiceClient (client.ts)
- the method names and input types exported by each service/ operation group

Provides:
- PiEngine

Invariants:
- A session-scoped events stream rejects not_found at its first next() for an unknown session and ends after session.deleted
- capabilities is PI_BARE_CAPABILITIES, the union of the built-in operation groups' declarations

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](service/images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](service/marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](service/sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](service/setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](service/usageMeters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEngine`](#interface-PiEngine) | class | ×1 | ×1 |  | `packages/harness-bridge/src/pi/engine.ts:80-240` |

<a id="interface-PiEngine"></a>

**`PiEngine`** · `packages/harness-bridge/src/pi/engine.ts:80-240` · class · ×1 files · ×1 uses

```ts
export class PiEngine implements Engine
```
