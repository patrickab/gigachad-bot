# `packages/harness-bridge/src/pi/index.ts`

Public entry of the Pi adapter: connects a program to the Pi service and offers Pi's logins.
Entry: Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine

Programs that want to run or read Pi sessions start here. It fills in defaults for Pi's agent dir, the sessions dir, the state dir and the Pi command, then connects to the long-lived service of that state dir. By default the calling process starts that service when none runs and replaces an older idle one; a caller can ask to use only a service another process starts.

Consumes:
- Pi's agent dir with its logins, models and settings, and the sessions dir, by default its `sessions/`

Provides:
- A connected engine, or `invalid_input` for bad options and `unavailable` when the service cannot be reached or started
- The failed turn result of a turn whose Pi process is gone, by which a consumer recognises a turn lost with the engine
- The login kinds over Pi's model providers and for adding a further Claude subscription
- The logins of connectors, typed without the access to a login that only the Pi adapter's own code gets
- What the agent registry must know about Pi as a harness: its built-in tools and its global instructions file

Invariants:
- The state dir must not lie inside the sessions dir
- A state dir belongs to one sessions dir: a running service that serves another one is refused `invalid_input`

Facts:
- A service started here lives in the calling process's cgroup; `runningServiceOnly` is for a process that must not own it
- With `ownService` a service started here runs in the calling process's group and ends with it, instead of outliving it
- With `runningServiceOnly` the call waits the given time for a service and then rejects `unavailable`, and it uses an older service as it is
- The agent dir defaults to `PI_CODING_AGENT_DIR`, else `~/.pi/agent`; it must exist
- The state dir defaults to `harness-bridge` inside the agent dir and decides which service is shared
- The Pi command only takes effect when this client starts the service; a running service keeps the one it was started with
- `replaceOutdatedSources` replaces an idle service started from other sources than this process, and nothing once this process's sources changed on disk; meant for one client per state dir that connects right at its start, and without effect beside `runningServiceOnly`

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/connectorLogins.ts`](connectorLogins.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/pi/providerLogins.ts`](providerLogins.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](wire/operations.ts.md)
- [`packages/harness-bridge/src/pi/wire/paths.ts`](wire/paths.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](../places/piAgentDir.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TURN_LEFT_WITHOUT_END`](wire/operations.ts.md#interface-TURN_LEFT_WITHOUT_END) | re-export | ×0 | ×0 | from packages/harness-bridge/src/pi/wire/operations.ts | `packages/harness-bridge/src/pi/index.ts:25` |
| [`claudeAccountLogin`](providerLogins.ts.md#interface-claudeAccountLogin) | re-export | ×0 | ×0 | from packages/harness-bridge/src/pi/providerLogins.ts | `packages/harness-bridge/src/pi/index.ts:24` |
| [`connectPi`](#interface-connectPi) | function | ×0 | ×0 | Rejects `invalid_input` for an agent dir that is no directory, a state dir inside the sessions dir or an empty… | `packages/harness-bridge/src/pi/index.ts:43-87` |
| [`piAgentHarness`](#interface-piAgentHarness) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/index.ts:29-33` |
| [`piConnectorLogins`](#interface-piConnectorLogins) | constant | ×0 | ×0 | The connector logins in Pi's agent dir, without the access to them that only `src/pi` has. | `packages/harness-bridge/src/pi/index.ts:36` |
| [`providerLogins`](providerLogins.ts.md#interface-providerLogins) | re-export | ×0 | ×0 | from packages/harness-bridge/src/pi/providerLogins.ts | `packages/harness-bridge/src/pi/index.ts:24` |

<a id="interface-TURN_LEFT_WITHOUT_END"></a>

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/pi/wire/operations.ts`](wire/operations.ts.md#interface-TURN_LEFT_WITHOUT_END)

<a id="interface-claudeAccountLogin"></a>

**`claudeAccountLogin`** · `packages/harness-bridge/src/pi/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/pi/providerLogins.ts`](providerLogins.ts.md#interface-claudeAccountLogin)

<a id="interface-connectPi"></a>

**`connectPi`** · `packages/harness-bridge/src/pi/index.ts:43-87` · function · ×0 files · ×0 uses

```ts
export async function connectPi(
  options: {
    /** Pi's agent dir: its logins, models and settings. Default: `piAgentDir()`. */
    agentDir?: string;
    /**
     * Holds the session files the engine lists, continues and creates; default Pi's own `<agentDir>/sessions`. Another
     * one needs a state dir of its own too: a service serves one sessions dir.
     */
    sessionsDir?: string;
    /** Directory of the service's own state; default `<agentDir>/harness-bridge`. Never inside the sessions dir. */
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
    /** A service this client starts belongs to it, see `OwnService`. Default: it outlives this process. */
    ownService?: OwnService;
  } = {},
): Promise<Engine>
```

Rejects `invalid_input` for an agent dir that is no directory, a state dir inside the sessions dir or an
empty `piCommand`, and `unavailable` when the service cannot be reached or started, or none came up in time with
`runningServiceOnly`.

<a id="interface-piAgentHarness"></a>

**`piAgentHarness`** · `packages/harness-bridge/src/pi/index.ts:29-33` · constant · ×0 files · ×0 uses

```ts
export const piAgentHarness: AgentHarness
```

<a id="interface-piConnectorLogins"></a>

**`piConnectorLogins`** · `packages/harness-bridge/src/pi/index.ts:36` · constant · ×0 files · ×0 uses

```ts
export const piConnectorLogins: (options?: { agentDir?: string }) => ConnectorLogins
```

The connector logins in Pi's agent dir, without the access to them that only `src/pi` has.

<a id="interface-providerLogins"></a>

**`providerLogins`** · `packages/harness-bridge/src/pi/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/pi/providerLogins.ts`](providerLogins.ts.md#interface-providerLogins)
