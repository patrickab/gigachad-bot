# `src/pi/service/eventLog.ts`

The Pi service's durable per-session and all-sessions event log with cursors and subscriptions.

The all scope carries `session.updated` and `session.deleted`. Nothing here or on the wire ends a subscription after a final event; the session scope's iteration is ended client-side by engine.ts after `session.deleted`.

Consumes:
- files under <stateDir>/events/

Provides:
- EventLog.append, subscribe(scope, from, deliver)

Invariants:
- replay and the switch to live delivery are one synchronous step
- appending `session.deleted` stores it in all.jsonl only, delivers it to both scopes' subscribers and removes `sessions/<id>.jsonl`; session code appends nothing for that session afterwards (an event appended later would create the file again)

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/files.ts`](../files.ts.md)

## Imported by

- [`src/pi/client.ts`](../client.ts.md)
- [`src/pi/service/protocol.ts`](protocol.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EventScope`](#interface-EventScope) | type | ×2 | ×4 |  | `src/pi/service/eventLog.ts:33` |
| [`EventLog`](#interface-EventLog) | class | ×1 | ×2 |  | `src/pi/service/eventLog.ts:47-161` |
| [`LoggedEvent`](#interface-LoggedEvent) | type | ×1 | ×1 | An event as session code appends it: the log gives it its cursor. | `src/pi/service/eventLog.ts:37` |

<a id="interface-EventScope"></a>

**`EventScope`** · `src/pi/service/eventLog.ts:33` · type · ×2 files · ×4 uses

```ts
export type EventScope
```

<a id="interface-EventLog"></a>

**`EventLog`** · `src/pi/service/eventLog.ts:47-161` · class · ×1 files · ×2 uses

```ts
export class EventLog
```

<a id="interface-LoggedEvent"></a>

**`LoggedEvent`** · `src/pi/service/eventLog.ts:37` · type · ×1 files · ×1 uses

```ts
export type LoggedEvent
```

An event as session code appends it: the log gives it its cursor.
