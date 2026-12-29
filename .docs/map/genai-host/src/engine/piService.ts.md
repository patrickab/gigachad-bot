# `genai-host/src/engine/piService.ts`

Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated.
Entry: Pi engine keeper process

The engine belongs to the service unit of the process that starts it. If genai-host did that, its next restart would end running agent turns. So a keeper in a unit of its own, or under `run.sh` where that unit is not installed, starts it and connects again every 2 seconds.

Consumes:
- harness-bridge's connect function, which starts, finds or replaces the engine service
- Its own environment, with the gateway variables the launcher exports

Provides:
- A running engine for genai-host to connect to
- The ready signal to systemd after the first successful connection

Invariants:
- Only this keeper sets `replaceOutdatedSources`: genai-host and agent-factory connect to the same service from their own checkouts and would replace each other's service in turns
- A service started by the keeper inherits its environment, the gateway variables included, but must not inherit NOTIFY_SOCKET
- The interval stays well below the 8 seconds genai-host's calls wait for an engine
- A failed connection is logged and tried again, never a reason to exit

Facts:
- The unit's KillMode=process leaves the service running when the keeper ends
- A keeper whose sources changed on disk replaces nothing, because a deploy may leave the checkout half updated; the keeper restarted at the deploy's end does the replacement
- An idle service of other sources is replaced; an outdated keeper still starts one when none runs

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KeeperOptions`](#interface-KeeperOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/piService.ts:12-17` |
| [`connectToCurrentService`](#interface-connectToCurrentService) | function | ×0 | ×0 | Reaches the service, starting it when none runs. An idle one of other sources is replaced, unless this process's own… | `genai-host/src/engine/piService.ts:34-37` |
| [`keepServiceUp`](#interface-keepServiceUp) | function | ×0 | ×0 | Connects afresh every round, for as long as `pause` resolves. | `genai-host/src/engine/piService.ts:40-51` |

<a id="interface-KeeperOptions"></a>

**`KeeperOptions`** · `genai-host/src/engine/piService.ts:12-17` · type · ×0 files · ×0 uses

```ts
export type KeeperOptions
```

<a id="interface-connectToCurrentService"></a>

**`connectToCurrentService`** · `genai-host/src/engine/piService.ts:34-37` · function · ×0 files · ×0 uses

```ts
export function connectToCurrentService(options: ConnectOptions = {}): Promise<Engine>
```

Reaches the service, starting it when none runs. An idle one of other sources is replaced, unless this process's own
sources changed on disk.

<a id="interface-keepServiceUp"></a>

**`keepServiceUp`** · `genai-host/src/engine/piService.ts:40-51` · function · ×0 files · ×0 uses

```ts
export async function keepServiceUp({ connect, pause, reportReady }: KeeperOptions): Promise<never>
```

Connects afresh every round, for as long as `pause` resolves.
