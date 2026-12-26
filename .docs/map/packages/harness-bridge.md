# `packages/harness-bridge`

Package through which apps configure, run and follow coding agents without depending on one agent program.

gigachad-bot runs its agent threads through it, and the agent factory runs each of its agents as such a thread. Its interface says what an operation means, and an adapter per agent program (a harness, today Pi) decides how it is done, so callers do not depend on the program behind it.

For a thread, the package merges global, role, project, agent and per-thread settings into one agent setup; an agent here is who the thread is (name, prompt and optional settings), read from files or another source. The Pi adapter then runs the session in a background service that starts the installed `pi` program as a child process and outlives the calling program, unless that program is a systemd unit whose stop ends every process of the unit. During the session the agent can call the app's own tools through the package's tool server, and message other agents where the app opened message pools. A reusable agent description (a role) runs as such a session and hands back its result.

## Boundaries

- Consumers use this package's contract and no engine types; from the Pi entry they import what connects to the engine and Pi-specific values such as a turn error text, and some tests also reach the Pi client and Pi launch paths by path
- completion-bridge and harness-bridge never import each other
- The engine runs the installed `pi` program, not Pi's SDK; Pi's npm packages serve its Pi extensions, the service's reading of partly streamed tool arguments and the schema entry, and their version is left open

## Where to change

- Change the interface apps call: read the adapter principle first: `packages/harness-bridge/README.md`, `packages/harness-bridge/src/conformance`, `packages/harness-bridge/src/contract.ts`
- Move to a new Pi version, or replace part of the engine with a Pi feature: `packages/harness-bridge/docs`, `packages/harness-bridge/src/pi`
- Change how global, role, project, agent and thread settings combine: `packages/harness-bridge/src/places`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`.docs/`](harness-bridge/.docs.md)                | Hand-written explanation of how agents message each other through harness-bridge's message pools. |
| [`docs/`](harness-bridge/docs.md)                  | Background reading on harness-bridge's Pi engine: why it is built as it is and which Pi behaviour it depends on. |
| [`src/`](harness-bridge/src.md)                    | Lets applications configure, run and follow coding agents through one interface, whichever agent program does the work. |
| [`.gitignore`](harness-bridge/.gitignore.md)       | Keeps the installed dependencies of the harness-bridge package out of git. |
| [`AGENTS.md`](harness-bridge/AGENTS.md.md)         | Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine. |
| [`README.md`](harness-bridge/README.md.md)         | Manual of harness-bridge: how apps run agents through it, configure roles, places and agents, and serve tools to them. |
| [`bunfig.toml`](harness-bridge/bunfig.toml.md)     | A temp folder of the run's own, removed with it. |
| [`package.json`](harness-bridge/package.json.md)   | Package manifest of harness-bridge: its seven public entries, check scripts and dependencies. |
| [`tsconfig.json`](harness-bridge/tsconfig.json.md) | TypeScript settings for type-checking harness-bridge's source and tests. |

## Imported by

- [`packages/agent-factory/scripts/`](agent-factory/scripts.md)
- [`packages/agent-factory/src/base/`](agent-factory/src/base.md)
- [`packages/agent-factory/src/scenarios/`](agent-factory/src/scenarios.md)
- [`src/frontend/lib/domain/`](../src/frontend/lib/domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](harness-bridge/src/pi/client.ts.md#interface-stopService) | function | ×3 | ×3 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. A service that is… | `packages/harness-bridge/src/pi/client.ts:269-280` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:269-280` · function · ×3 files · ×3 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
A service that is already stopping is not waited for: its process may still use `stateDir` afterwards.
