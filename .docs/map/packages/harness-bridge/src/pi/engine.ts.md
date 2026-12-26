# `packages/harness-bridge/src/pi/engine.ts`

The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service.

Consumers of harness-bridge drive any coding agent through one `Engine` contract; this is the version for Pi. It holds no session state itself: sessions, turns and files belong to the service. Run hooks, the handoff request, the check and conversion of messages and a few corrections to event streams are handled on this side of the connection.

Consumes:
- An open client connection to the Pi service
- The operations declared in `wire/operations.ts`, which give each call its input and output type
- The capabilities declared there per operation group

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
- `createSession` and `setAgent` with an MCP server that has `signIn` or `isOnDemand` call service methods of their own, checked before every other choice, so an older service rejects `outdated` instead of reaching the server without its login
- Otherwise a `toolLimit`, or an MCP server listing `tools`, takes a method of its own, so an older service rejects `outdated` instead of giving the agent every tool
- The server tool list is checked before `toolLimit` and `afterStep`, since services that know those methods still ignore the list
- A session with `afterStep` is created through a method of the step hook group, so an older, still busy service rejects `outdated` instead of creating it without the hook
- A listing's `skip` is sent as the offset cursor the service pages by, so a running service from before the option serves it; the refusal of a bad `skip` happens here
- An injection with a `key` calls a service method of its own, so an older service rejects `outdated` instead of ignoring the key

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](wire/operations.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](wire/protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEngine`](#interface-PiEngine) | class | ×1 | ×1 |  | `packages/harness-bridge/src/pi/engine.ts:93-277` |

<a id="interface-PiEngine"></a>

**`PiEngine`** · `packages/harness-bridge/src/pi/engine.ts:93-277` · class · ×1 files · ×1 uses

```ts
export class PiEngine implements Engine
```
