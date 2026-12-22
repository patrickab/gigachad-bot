# `packages/harness-bridge/src/pi/service/eventLog.ts`

The Pi service's durable event log: every `EngineEvent` the service's session code appends, readable by scope from a…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EventScope`](#interface-EventScope) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:33` |
| [`EventLog`](#interface-EventLog) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:47-161` |
| [`LoggedEvent`](#interface-LoggedEvent) | type | ×1 | ×1 | An event as session code appends it: the log gives it its cursor. | `packages/harness-bridge/src/pi/service/eventLog.ts:37` |

<a id="interface-EventScope"></a>

**`EventScope`** · `packages/harness-bridge/src/pi/service/eventLog.ts:33` · type · ×2 files · ×4 uses

```ts
export type EventScope
```

<a id="interface-EventLog"></a>

**`EventLog`** · `packages/harness-bridge/src/pi/service/eventLog.ts:47-161` · class · ×1 files · ×2 uses

```ts
export class EventLog
```

<a id="interface-LoggedEvent"></a>

**`LoggedEvent`** · `packages/harness-bridge/src/pi/service/eventLog.ts:37` · type · ×1 files · ×1 uses

```ts
export type LoggedEvent
```

An event as session code appends it: the log gives it its cursor.
