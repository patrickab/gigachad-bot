# `packages/harness-bridge/src/pi/service/connectorRelay.ts`

The connector relay of the Pi service: one loopback HTTP server through which sessions reach every MCP server with a…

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
| [`ConnectorSession`](#interface-ConnectorSession) | type | ×2 | ×2 | What one Pi process may reach; `close` it once that process is gone. | `packages/harness-bridge/src/pi/service/connectorRelay.ts:41-47` |
| [`ConnectorRelay`](#interface-ConnectorRelay) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/connectorRelay.ts:51-135` |

<a id="interface-ConnectorSession"></a>

**`ConnectorSession`** · `packages/harness-bridge/src/pi/service/connectorRelay.ts:41-47` · type · ×2 files · ×2 uses

```ts
export type ConnectorSession
```

What one Pi process may reach; `close` it once that process is gone.

<a id="interface-ConnectorRelay"></a>

**`ConnectorRelay`** · `packages/harness-bridge/src/pi/service/connectorRelay.ts:51-135` · class · ×1 files · ×2 uses

```ts
export class ConnectorRelay
```
