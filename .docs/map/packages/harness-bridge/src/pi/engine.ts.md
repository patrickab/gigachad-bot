# `packages/harness-bridge/src/pi/engine.ts`

The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service.

Consumers of harness-bridge drive any coding agent through one `Engine` contract; this is the version for Pi. It holds no session state itself: sessions, turns and files belong to the service. Run hooks, the handoff request, the check and conversion of messages and a few corrections to event streams are handled on this side of the connection.

Consumes:
- An open client connection to the Pi service
- The service's method names and input shapes, defined by each operation group
- The capability list the service's operation groups declare

Provides:
- Every engine operation for Pi sessions
- Event streams of one session that reject `not_found` for an unknown session and end right after its deletion

Invariants:
- A session's event subscription is opened without waiting for the session check, so the check delays no subscription

Facts:
- A handoff has no service method: it is a side question (`btw`) with a schema and, unless the caller gives one, a default request to hand off the work
- An operation an older, still busy service lacks rejects `outdated`, raised by the client
- A read-only move calls a service method of its own, so for a service that does not know read-only and cannot be replaced now the client rejects `outdated` instead of the session being moved writable
- The deletion end of a session stream is made here because the service has no frame that ends one subscription without an error
- A session check that fails for another reason than `not_found` is ignored: the event iteration reports a lost connection itself
- The engine's own `capabilities` come from this code, not from the running service, so an older service can lack a declared one
- Messages and side questions join their text parts with line breaks and pass images apart, so the order of text and images is lost
- A message without text and images is refused here, before the service is asked
- Closing the engine ends this connection's run hooks; the service and its sessions keep running
- `createSession` and `setAgent` with a `toolLimit` call service methods of their own, so an older service rejects `outdated` instead of giving the agent every tool
- A session with `afterStep` is created through a method of the step hook group, so an older, still busy service rejects `outdated` instead of creating it without the hook
- A listing's `skip` is sent as the offset cursor the service pages by, so a running service from before the option serves it; the refusal of a bad `skip` happens here

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](service/images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](service/marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelRequests.ts`](service/modelRequests.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/rename.ts`](service/rename.ts.md)
- [`packages/harness-bridge/src/pi/service/resourceUsage.ts`](service/resourceUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](service/sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](service/setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolLimit.ts`](service/toolLimit.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](service/usageMeters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEngine`](#interface-PiEngine) | class | ×1 | ×1 |  | `packages/harness-bridge/src/pi/engine.ts:95-295` |

<a id="interface-PiEngine"></a>

**`PiEngine`** · `packages/harness-bridge/src/pi/engine.ts:95-295` · class · ×1 files · ×1 uses

```ts
export class PiEngine implements Engine
```
