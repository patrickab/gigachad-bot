# `packages/harness-bridge/src/pi/index.ts`

Public entry of the Pi engine: checks the given directories and connects a program to the Pi service.
Entry: Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine

Programs that want to run or read Pi sessions start here. It fills in defaults for Pi's agent dir, the state dir and the Pi command, then connects to the long-lived service of that state dir. By default the calling process starts that service when none runs and replaces an older idle one; a caller can ask to use only a service another process starts.

Consumes:
- Pi's agent dir, whose `sessions/` holds the session files

Provides:
- A connected engine, or `invalid_input` for bad options and `unavailable` when the service cannot be reached or started
- The failed turn result of a turn whose Pi process is gone, by which a consumer recognises a turn lost with the engine

Invariants:
- The state dir must not lie inside Pi's sessions directory

Facts:
- A service started here lives in the calling process's cgroup; `runningServiceOnly` is for a process that must not own it
- With `runningServiceOnly` the call waits the given time for a service and then rejects `unavailable`, and it uses an older service as it is
- The agent dir defaults to `PI_CODING_AGENT_DIR`, else `~/.pi/agent`; it must exist
- The state dir defaults to `harness-bridge` inside the agent dir and decides which service is shared
- The Pi command only takes effect when this client starts the service; a running service keeps the one it was started with
- `replaceOutdatedSources` replaces an idle service started from other sources than this process, and nothing once this process's sources changed on disk; meant for one client per state dir that connects right at its start, and without effect beside `runningServiceOnly`

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/pi/service/paths.ts`](service/paths.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](../places/piAgentDir.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TURN_LEFT_WITHOUT_END`](transcriptItems.ts.md#interface-TURN_LEFT_WITHOUT_END) | re-export | ×0 | ×0 | from packages/harness-bridge/src/pi/transcriptItems.ts | `packages/harness-bridge/src/pi/index.ts:19` |
| [`connectPi`](#interface-connectPi) | function | ×0 | ×0 | Rejects `invalid_input` for an agent dir that is no directory, a state dir inside its `sessions/` or an empty… | `packages/harness-bridge/src/pi/index.ts:28-63` |

<a id="interface-TURN_LEFT_WITHOUT_END"></a>

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md#interface-TURN_LEFT_WITHOUT_END)

<a id="interface-connectPi"></a>

**`connectPi`** · `packages/harness-bridge/src/pi/index.ts:28-63` · function · ×0 files · ×0 uses

```ts
export async function connectPi(
  options: {
    /** Pi's agent dir; its `sessions/` holds the session files the engine lists and continues. Default: `piAgentDir()`. */
    agentDir?: string;
    /** Directory of the service's own state; default `<agentDir>/harness-bridge`. Never inside `sessions/`. */
    stateDir?: string;
    /** The command that runs Pi, argv without Pi's own arguments; default `["pi"]`. Tests pass the fake Pi. */
    piCommand?: string[];
    /**
     * Never start or replace the service, now or at a later reconnect: wait up to `waitMs` for the one another process
     * starts, and use an older one as it is. Default: start and replace.
     */
    runningServiceOnly?: RunningServiceOnly;
    /**
     * Replace an idle service started from other sources than this process, but nothing once this process's sources
     * changed on disk: a process started after the change replaces the service then. Set it in one client of a state
     * dir only (clients of different checkouts would replace each other's service in turns) and connect with it right
     * at the process's start, when its own sources are recorded. Default: false. Without effect beside
     * `runningServiceOnly`.
     */
    replaceOutdatedSources?: boolean;
  } = {},
): Promise<Engine>
```

Rejects `invalid_input` for an agent dir that is no directory, a state dir inside its `sessions/` or an empty
`piCommand`, and `unavailable` when the service cannot be reached or started, or none came up in time with
`runningServiceOnly`.
