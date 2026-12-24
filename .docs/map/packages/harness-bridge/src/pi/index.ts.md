# `packages/harness-bridge/src/pi/index.ts`

Public entry of the Pi engine: checks the given directories and connects a program to the Pi service.
Entry: Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine

Programs that want to run or read Pi sessions start here. It fills in defaults for Pi's agent dir, the state dir and the Pi command, then connects to the long-lived service of that state dir. By default the calling process starts that service when none runs and replaces an older idle one; a caller can opt to only use a running one.

Consumes:
- Pi's agent dir, whose `sessions/` holds the session files

Provides:
- A connected engine, or `invalid_input` for bad options and `unavailable` when the service cannot be reached or started
- With `runningServiceOnly`: a connection that never starts or replaces the service, at connect or at any reconnect

Invariants:
- The state dir must not lie inside Pi's sessions directory

Facts:
- A service lives in the cgroup of the process that started it: a program whose restart ends its cgroup must pass `runningServiceOnly`
- The state dir defaults to `harness-bridge` inside the agent dir and decides which service is shared
- The Pi command only takes effect when this call starts the service; a running service keeps the one it was started with

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/pi/service/paths.ts`](service/paths.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](../places/piAgentDir.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`connectPi`](#interface-connectPi) | function | ×0 | ×0 | Rejects `invalid_input` for an agent dir that is no directory, a state dir inside its `sessions/` or an empty… | `packages/harness-bridge/src/pi/index.ts:20-41` |

<a id="interface-connectPi"></a>

**`connectPi`** · `packages/harness-bridge/src/pi/index.ts:20-41` · function · ×0 files · ×0 uses

```ts
export async function connectPi(
  options: {
    /** Pi's agent dir; its `sessions/` holds the session files the engine lists and continues. Default: `piAgentDir()`. */
    agentDir?: string;
    /** Directory of the service's own state; default `<agentDir>/harness-bridge`. Never inside `sessions/`. */
    stateDir?: string;
    /** The command that runs Pi, argv without Pi's own arguments; default `["pi"]`. Tests pass the fake Pi. */
    piCommand?: string[];
  } = {},
): Promise<Engine>
```

Rejects `invalid_input` for an agent dir that is no directory, a state dir inside its `sessions/` or an empty
`piCommand`, and `unavailable` when the service cannot be reached or started.
