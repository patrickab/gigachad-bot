# `src/pi/index.ts`

Public entry `harness-bridge/pi`: validates options and returns a PiEngine on a connection to the state dir's service.
Entry: connectPi

Resolves agentDir/stateDir/piCommand, checks the agent dir is a directory, the state dir is not inside `<agentDir>/sessions` and piCommand is non-empty, then connects (or starts) the detached service and wraps the connection.

Consumes:
- connectService (client.ts)
- PiEngine (engine.ts)
- defaultStateDir and isInside (service/paths.ts)
- piAgentDir (places)

Provides:
- connectPi: Promise<Engine>; rejects invalid_input for bad options, unavailable when the service cannot be reached

Invariants:
- No Pi package is imported; the only seam to Pi is the child process the service starts

Facts:
- Default piCommand is ["pi"]; default stateDir is <agentDir>/harness-bridge

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/client.ts`](client.ts.md)
- [`src/pi/engine.ts`](engine.ts.md)
- [`src/pi/service/paths.ts`](service/paths.ts.md)
- [`src/places/piAgentDir.ts`](../places/piAgentDir.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`connectPi`](#interface-connectPi) | function | ×0 | ×0 | Rejects `invalid_input` for an agent dir that is no directory, a state dir inside its `sessions/` or an empty… | `src/pi/index.ts:20-41` |

<a id="interface-connectPi"></a>

**`connectPi`** · `src/pi/index.ts:20-41` · function · ×0 files · ×0 uses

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
