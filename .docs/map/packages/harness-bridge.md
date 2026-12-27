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
| [`stopService`](harness-bridge/src/pi/client.ts.md#interface-stopService) | function | ×3 | ×3 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. A service that is… | `packages/harness-bridge/src/pi/client.ts:271-282` |
| [`CORE_METHODS`](harness-bridge/src/pi/wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` |
| [`ClientFrame`](harness-bridge/src/pi/wire/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` |
| [`LineSplitter`](harness-bridge/src/pi/wire/protocol.ts.md#interface-LineSplitter) | class | ×1 | ×1 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` |
| [`MODEL_REQUEST_METHODS`](harness-bridge/src/pi/wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:279-281` |
| [`PROTOCOL_VERSION`](harness-bridge/src/pi/wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/wire/protocol.ts:40` |
| [`SESSION_METHODS`](harness-bridge/src/pi/wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×2 | What the sessions themselves answer, in no operation group. | `packages/harness-bridge/src/pi/wire/operations.ts:83-91` |
| [`ServiceInfo`](harness-bridge/src/pi/wire/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` |
| [`SessionPageInput`](harness-bridge/src/pi/wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | A page of a session's list, by the offset cursor the service pages by. | `packages/harness-bridge/src/pi/wire/operations.ts:58` |
| [`decodeFrameOrNull`](harness-bridge/src/pi/wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` |
| [`defaultStateDir`](harness-bridge/src/pi/wire/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/wire/paths.ts:30-32` |
| [`encodeFrame`](harness-bridge/src/pi/wire/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` |
| [`pageOf`](harness-bridge/src/values.ts.md#interface-pageOf) | function | ×1 | ×2 | One page of `items`: from the `cursor`'s offset (default 0), `limit` items (default all). | `packages/harness-bridge/src/values.ts:30-36` |
| [`servicePaths`](harness-bridge/src/pi/wire/paths.ts.md#interface-servicePaths) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:39-48` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:271-282` · function · ×3 files · ×3 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
A service that is already stopping is not waited for: its process may still use `stateDir` afterwards.

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` · constant · ×1 files · ×1 uses

```ts
export const CORE_METHODS
```

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` · type · ×1 files · ×1 uses

```ts
export type ClientFrame
```

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` · class · ×1 files · ×1 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.
- Only the new chunk is searched: searching the held part again would cost the square of a line's length

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:279-281` · constant · ×1 files · ×1 uses

```ts
export const MODEL_REQUEST_METHODS
```

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:40` · constant · ×1 files · ×1 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new
method needs no raise.

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:83-91` · constant · ×1 files · ×2 uses

```ts
export const SESSION_METHODS
```

What the sessions themselves answer, in no operation group.

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` · type · ×1 files · ×1 uses

```ts
export type ServiceInfo
```

**`SessionPageInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:58` · type · ×1 files · ×2 uses

```ts
export type SessionPageInput
```

A page of a session's list, by the offset cursor the service pages by.

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` · function · ×1 files · ×1 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`defaultStateDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` · function · ×1 files · ×1 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`pageOf`** · `packages/harness-bridge/src/values.ts:30-36` · function · ×1 files · ×2 uses

```ts
export function pageOf<T>(items: readonly T[], options: { cursor?: Cursor; limit?: number } = {}): Page<T>
```

One page of `items`: from the `cursor`'s offset (default 0), `limit` items (default all).

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:39-48` · function · ×1 files · ×1 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
