# `packages/harness-bridge/src/pi/service/connectorRelay.ts`

Lets agent sessions reach MCP servers that need a login without any session holding the login.

Consumes:
- `ConnectorCredentials` for the login and the server's own headers

Provides:
- A loopback address and token per Pi process, valid until that process is gone
- The key of a stdio server in its environment, and whether it was replaced since

Invariants:
- Only MCP's headers pass, either way: never the session's token, the server's cookies or its sign-in challenge

Facts:
- Bun holds status and headers back until the first body chunk, so an event stream gets an SSE comment first: Pi takes a silent stream for one that never opened
- A server's 401 or 403 must not reach Pi as such, or Pi asks for a sign-in of its own: a JSON-RPC request gets a JSON-RPC error, anything else a 403 without challenge; a failed fetch likewise as 502
- A 401 can follow a renewal that failed for a passing reason, so the message does not say the login is gone
- A stdio login that cannot be read counts as unchanged: the running Pi keeps its key
- It listens only from the first http server with a sign-in on, without an idle timeout

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/connectorLogins.ts`](../connectorLogins.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectorSession`](#interface-ConnectorSession) | type | ×2 | ×2 | What one Pi process may reach; `close` it, which ends its open streams, once that process is gone. | `packages/harness-bridge/src/pi/service/connectorRelay.ts:23-29` |
| [`ConnectorRelay`](#interface-ConnectorRelay) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/connectorRelay.ts:33-119` |

<a id="interface-ConnectorSession"></a>

**`ConnectorSession`** · `packages/harness-bridge/src/pi/service/connectorRelay.ts:23-29` · type · ×2 files · ×2 uses

```ts
export type ConnectorSession
```

What one Pi process may reach; `close` it, which ends its open streams, once that process is gone.

<a id="interface-ConnectorRelay"></a>

**`ConnectorRelay`** · `packages/harness-bridge/src/pi/service/connectorRelay.ts:33-119` · class · ×1 files · ×2 uses

```ts
export class ConnectorRelay
```
