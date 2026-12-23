# `packages/harness-bridge/src/pi/index.ts`

Entry harness-bridge/pi: connectPi, the Pi engine's constructor.

Options agentDir (default piAgentDir(): PI_CODING_AGENT_DIR else ~/.pi/agent), stateDir (default <agentDir>/harness-bridge, never inside sessions/), piCommand (default ["pi"]). The agent dir must exist.

Consumes:
- connectService
- piAgentDir
- defaultStateDir

Provides:
- connectPi(options?): Promise<Engine>

Invariants:
- No option to avoid starting the service
- Rejects invalid_input for a missing agent dir, a state dir inside sessions/ or an empty piCommand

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
