# `packages/harness-bridge/src/pi/wire/serviceLaunch.ts`

How a client starts a Pi service: the JSON argument `client.ts` passes to `service/main.ts`. Types only. Resolved paths…

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](../service/main.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](../service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](../service/server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceLaunch`](#interface-ServiceLaunch) | type | ×2 | ×5 | How a client starts a service: its settings plus what tests add. | `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:18-23` |
| [`ServiceSettings`](#interface-ServiceSettings) | type | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:4-15` |

<a id="interface-ServiceLaunch"></a>

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:18-23` · type · ×2 files · ×5 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

<a id="interface-ServiceSettings"></a>

**`ServiceSettings`** · `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:4-15` · type · ×2 files · ×6 uses

```ts
export type ServiceSettings
```
