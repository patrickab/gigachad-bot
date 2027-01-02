# `packages/harness-bridge`

Package through which apps configure, run and follow coding agents without depending on one agent program.

gigachad-bot runs its agent threads through it, and the agent factory runs each of its agents as such a thread. Its interface says what an operation means, and an adapter per agent program (a harness, today Pi) decides how it is done, so callers do not depend on the program behind it.

For a thread, the package merges global, role, project, agent and per-thread settings into one agent setup; an agent here is who the thread is (name, prompt and optional settings), read from files or another source. The Pi adapter then runs the session in a background service that starts the installed `pi` program as a child process and outlives the calling program, unless that program is a systemd unit whose stop ends every process of the unit, or asked for a service of its own, which runs in its process group. During the session the agent can call the app's own tools through the package's tool server, message other agents where the app opened message pools, and hand single tasks to hidden sessions (subagents) where the app offers that. A reusable agent description (a role) runs as such a session and hands back its result. The package also keeps the agents, skills and connectors (MCP servers agents name) the owner installed, says what anything needing a login offers to a sign-in flow, and holds the allow-list of environment variables that keeps secrets from agents' shell commands, unless a setup switches that off, and from the agent factory's background processes; the app's backend applies the same list to a user's `!` commands.

## Boundaries

- Consumers use this package's contract and no engine types; from the Pi entry they import what connects to the engine, Pi's sign-ins and agent harness, and Pi-specific values such as a turn error text, and some tests also reach the Pi client, launch and extension files by path
- completion-bridge and harness-bridge never import each other
- The engine runs the installed `pi` program, not Pi's SDK; Pi's npm packages serve its Pi extensions, its sign-ins to model providers and connectors, the service's reading of partly streamed tool arguments and the schema entry, and their version is left open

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
| [`bunfig.toml`](harness-bridge/bunfig.toml.md)     | Gives this package's test runs a temporary folder of their own, removed when the run ends. |
| [`package.json`](harness-bridge/package.json.md)   | Package manifest of harness-bridge: its nine public entries, check scripts and dependencies. |
| [`tsconfig.json`](harness-bridge/tsconfig.json.md) | TypeScript settings for type-checking harness-bridge's source and tests. |

## Imported by

- [`packages/agent-factory/scripts/`](agent-factory/scripts.md)
- [`packages/agent-factory/src/base/`](agent-factory/src/base.md)
- [`packages/agent-factory/src/scenarios/`](agent-factory/src/scenarios.md)
- [`src/frontend/lib/domain/`](../src/frontend/lib/domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](harness-bridge/src/pi/client.ts.md#interface-stopService) | function | ×2 | ×2 | Stops the service and waits until its process is gone; returns at once when none runs or it is stopping already. | `packages/harness-bridge/src/pi/client.ts:239-250` |
| [`CORE_METHODS`](harness-bridge/src/pi/wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×1 | Never change their shape: clients of any version replace an older service through them. | `packages/harness-bridge/src/pi/wire/protocol.ts:33-39` |
| [`ClientFrame`](harness-bridge/src/pi/wire/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:62-65` |
| [`LineSplitter`](harness-bridge/src/pi/wire/protocol.ts.md#interface-LineSplitter) | class | ×1 | ×1 | Splits a stream of text chunks into its lines, holding a partial last one until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:117-127` |
| [`MODEL_REQUEST_METHODS`](harness-bridge/src/pi/wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:224-226` |
| [`PROTOCOL_VERSION`](harness-bridge/src/pi/wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised when a method is removed or its shape or the events of a scope change; a new method needs no raise. By it a… | `packages/harness-bridge/src/pi/wire/protocol.ts:30` |
| [`SESSION_METHODS`](harness-bridge/src/pi/wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×2 | What a service answers whatever its operation groups. | `packages/harness-bridge/src/pi/wire/operations.ts:72-80` |
| [`ServiceInfo`](harness-bridge/src/pi/wire/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:41-51` |
| [`SessionPageInput`](harness-bridge/src/pi/wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | `cursor`: how many items to skip. | `packages/harness-bridge/src/pi/wire/operations.ts:48` |
| [`decodeFrameOrNull`](harness-bridge/src/pi/wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:79-86` |
| [`defaultStateDir`](harness-bridge/src/pi/wire/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:22-24` |
| [`encodeFrame`](harness-bridge/src/pi/wire/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:74-76` |
| [`pageOf`](harness-bridge/src/values.ts.md#interface-pageOf) | function | ×1 | ×2 | One page of `items`, all by default. A `cursor` it did not make and a `limit` below 1 reject `invalid_input`. | `packages/harness-bridge/src/values.ts:41-47` |
| [`servicePaths`](harness-bridge/src/pi/wire/paths.ts.md#interface-servicePaths) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:30-39` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:239-250` · function · ×2 files · ×2 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service and waits until its process is gone; returns at once when none runs or it is stopping already.

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:33-39` · constant · ×1 files · ×1 uses

```ts
export const CORE_METHODS
```

Never change their shape: clients of any version replace an older service through them.

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:62-65` · type · ×1 files · ×1 uses

```ts
export type ClientFrame
```

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:117-127` · class · ×1 files · ×1 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into its lines, holding a partial last one until its end arrives.

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:224-226` · constant · ×1 files · ×1 uses

```ts
export const MODEL_REQUEST_METHODS
```

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:30` · constant · ×1 files · ×1 uses

```ts
export const PROTOCOL_VERSION
```

Raised when a method is removed or its shape or the events of a scope change; a new method needs no raise. By it a
client that misses a method knows whether the service or itself is too old.

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:72-80` · constant · ×1 files · ×2 uses

```ts
export const SESSION_METHODS
```

What a service answers whatever its operation groups.

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:41-51` · type · ×1 files · ×1 uses

```ts
export type ServiceInfo
```

**`SessionPageInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:48` · type · ×1 files · ×2 uses

```ts
export type SessionPageInput
```

`cursor`: how many items to skip.

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:79-86` · function · ×1 files · ×1 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`defaultStateDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`pageOf`** · `packages/harness-bridge/src/values.ts:41-47` · function · ×1 files · ×2 uses

```ts
export function pageOf<T>(items: readonly T[], options: { cursor?: Cursor; limit?: number } = {}): Page<T>
```

One page of `items`, all by default. A `cursor` it did not make and a `limit` below 1 reject `invalid_input`.

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
