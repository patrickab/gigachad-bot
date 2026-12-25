# `genai-host/src/engine/piService.ts`

Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated.
Entry: Pi engine keeper process

The engine belongs to the service unit of the process that starts it. If genai-host did that, its next restart would end running agent turns. So genai-host leaves starting and replacing the engine to this keeper, which runs in a unit of its own, or under `run.sh` where that unit is not installed, and connects again every 2 seconds to see that the engine is there.

Consumes:
- harness-bridge's connect function, which starts, finds or replaces the engine service
- Its own environment, with the gateway variables the launcher exports, which the engine inherits

Provides:
- A running engine for genai-host to connect to, brought back on a later round after it ended
- The ready signal to systemd after the first successful connection, so units ordered after it find the engine up

Invariants:
- It connects with the same default directories as genai-host, so both reach the one engine
- The interval stays well below the time genai-host's calls wait for an engine (8 seconds in `index.ts`), so a call made after a crash is delayed and does not fail; a call under way when the engine crashes fails
- A failed connection is logged and tried again, never a reason to exit
- The systemd notify socket is removed from its environment before the engine starts, so the engine does not inherit it
- It is the only client of the engine that compares sources: others connect from checkouts of their own and would replace each other's engine in turns

Facts:
- Ending this process leaves the engine running, which relies on `KillMode=process` in its unit
- A restarted keeper replaces an engine started from other sources than its own, only once it is idle: a busy one refuses until a later round
- A keeper whose own sources changed on disk replaces nothing, because a deploy updates the checkout in place before it installs packages; the deploy restarts the keeper after that
- An outdated keeper still starts an engine when none runs, so an engine that ends while a deploy is under way is started from a possibly incomplete checkout

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KeeperOptions`](#interface-KeeperOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/piService.ts:28-35` |
| [`connectToCurrentService`](#interface-connectToCurrentService) | function | ×0 | ×0 | Reaches the service, starting it or, while this process's sources are those on disk, replacing an idle one of others. | `genai-host/src/engine/piService.ts:49-51` |
| [`keepServiceUp`](#interface-keepServiceUp) | function | ×0 | ×0 | Connects afresh every round, for as long as `pause` resolves: a failed connect only waits for the next round. | `genai-host/src/engine/piService.ts:54-64` |

<a id="interface-KeeperOptions"></a>

**`KeeperOptions`** · `genai-host/src/engine/piService.ts:28-35` · type · ×0 files · ×0 uses

```ts
export type KeeperOptions
```

<a id="interface-connectToCurrentService"></a>

**`connectToCurrentService`** · `genai-host/src/engine/piService.ts:49-51` · function · ×0 files · ×0 uses

```ts
export function connectToCurrentService(options: ConnectOptions = {}): Promise<Engine>
```

Reaches the service, starting it or, while this process's sources are those on disk, replacing an idle one of others.

<a id="interface-keepServiceUp"></a>

**`keepServiceUp`** · `genai-host/src/engine/piService.ts:54-64` · function · ×0 files · ×0 uses

```ts
export async function keepServiceUp({ connect, pause, reportReady }: KeeperOptions): Promise<never>
```

Connects afresh every round, for as long as `pause` resolves: a failed connect only waits for the next round.
