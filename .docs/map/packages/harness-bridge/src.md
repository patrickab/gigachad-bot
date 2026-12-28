# `packages/harness-bridge/src`

Lets applications configure, run and follow coding agents through one interface, whichever agent program does the work.

gigachad-bot and agent-factory use this library so that their code does not have to know how a particular agent program (a harness, such as Pi) works. They still name Pi to connect, and it is the harness agent-factory's agents run on by default; agent-factory runs all its agents as threads of this library's engine. The operations and events not every harness offers are named capabilities that callers can check first; a built-in tool or extra setting a harness cannot apply has none, and an agent definition holding it is refused.

`contract.ts` defines the engine operations, and `pi/` implements them for Pi in a background service that outlives the calling program, unless that program is a systemd unit whose stop ends every process of the unit or asked for a service of its own, which ends with its process group. For a thread's setup, `places/` merges global, role, project, agent and per-thread settings into one agent definition and completes its Pi settings for the engine; `roles/` runs a reusable agent description as a session and returns its result. `agents/` reads and checks agents (who a thread is: name, description, prompt, optional settings) and answers what each adds to a thread, as layers in the shape `places/` defines; it can also read a single agent file and make it a role that runs that agent alone. `connectors/` defines a connector, an MCP server defined once and named by agents, and the shape of its logins, makes one from an address by asking the server there, and makes connectors available to agents and to the sign-in flow; `library/` keeps the agents, skills and connectors the owner installed, in every version. `logins/` defines what anything needing a login offers to a sign-in flow; the one for Pi's model providers lies in `pi/`, which also keeps the logins of connectors in Pi's own login file. During a session the agent calls the application's own tools through the server in `tools/`. `messagePools/` lets agents that share a pool message each other: the application says who is in a pool, agents write through one tool, and the messages are stored and then delivered through the engine, or over the event stream of the server in `tools/` to sessions the engine does not run. `conformance/` tests an engine against a large part of what the contract's comments promise. `schema/` passes Pi's schema library on to consumers whose own code is to name no Pi package.

## Boundaries

- The main entry exports no engine code, apart from the Pi extras, their completion and the lookup of Pi's agent directory; the Pi engine, tool server, message pools and conformance kit have entries of their own
- The contract stays free of engine specifics, except for the Pi settings type and its path checks

## Where to change

- Add or change an operation every engine offers: `packages/harness-bridge/src/conformance`, `packages/harness-bridge/src/contract.ts`, `packages/harness-bridge/src/pi`
- Support another agent program: `packages/harness-bridge/src/conformance`, `packages/harness-bridge/src/contract.ts`
- Change which setting wins when several sources set it: `packages/harness-bridge/src/places`
- Correct the token figures shown for an agent's context window: `packages/harness-bridge/src/pi/contextBreakdown.ts`

## Parent

- [`packages/harness-bridge/`](../harness-bridge.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`agents/`](src/agents.md)                          | Defines who an agent thread is: reads agents and their optional settings and turns them into settings for a thread. |
| [`conformance/`](src/conformance.md)                | Shared test kit that every engine adapter must pass to prove it runs coding agents as harness-bridge promises. |
| [`connectors/`](src/connectors.md)                  | Defines connectors, the MCP servers agents name, and gives them to agent threads and to the sign-in flow. |
| [`library/`](src/library.md)                        | Keeps the agents, skills and connectors the owner installed, in every version, and offers them to agent threads. |
| [`logins/`](src/logins.md)                          | Defines what anything needing a login must offer, so that one sign-in flow serves model providers, connectors and more. |
| [`messagePools/`](src/messagePools.md)              | Lets agents that work together message each other: stores the messages, delivers them and gives agents the tool. |
| [`pi/`](src/pi.md)                                  | The Pi adapter of harness-bridge: lets a program run, follow and read sessions of the Pi coding agent. |
| [`places/`](src/places.md)                          | Works out an agent thread's full setup by merging global, role, project, agent and per-thread settings. |
| [`roles/`](src/roles.md)                            | Loads reusable agent descriptions (roles) from files and runs them as agent sessions that return a result. |
| [`schema/`](src/schema.md)                          | Passes Pi's schema library on to consumers whose own code is to name no Pi package. |
| [`skills/`](src/skills.md)                          | Looks up the user's personal skills on disk, so a person can list them and call one by name. |
| [`tools/`](src/tools.md)                            | The tool server kit: lets a program offer its own tools to agent threads of any harness over local HTTP. |
| [`contextBreakdown.ts`](src/contextBreakdown.ts.md) | Works out what fills an agent's context window: prompt, context files, tools, skills and conversation, in tokens. |
| [`contract.ts`](src/contract.ts.md)                 | Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions. |
| [`index.ts`](src/index.ts.md)                       | Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine. |
| [`values.ts`](src/values.ts.md)                     | Small shared helpers of harness-bridge: checking values, lenient JSON parsing and paging through lists. |

## Entry points

- [`packages/harness-bridge/src/index.ts`](src/index.ts.md) — Main entry of the package: engine contract, agents, roles, places, skills, connectors, library and login kinds

## Imported by

- [`packages/agent-factory/scripts/`](../agent-factory/scripts.md)
- [`packages/agent-factory/src/base/`](../agent-factory/src/base.md)
- [`packages/agent-factory/src/scenarios/`](../agent-factory/src/scenarios.md)
- [`src/frontend/lib/domain/`](../../src/frontend/lib/domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](src/pi/client.ts.md#interface-stopService) | function | ×3 | ×3 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. A service that is… | `packages/harness-bridge/src/pi/client.ts:271-282` |
| [`CORE_METHODS`](src/pi/wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` |
| [`ClientFrame`](src/pi/wire/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` |
| [`LineSplitter`](src/pi/wire/protocol.ts.md#interface-LineSplitter) | class | ×1 | ×1 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` |
| [`MODEL_REQUEST_METHODS`](src/pi/wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:279-281` |
| [`PROTOCOL_VERSION`](src/pi/wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/wire/protocol.ts:40` |
| [`SESSION_METHODS`](src/pi/wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×2 | What the sessions themselves answer, in no operation group. | `packages/harness-bridge/src/pi/wire/operations.ts:83-91` |
| [`ServiceInfo`](src/pi/wire/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` |
| [`SessionPageInput`](src/pi/wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | A page of a session's list, by the offset cursor the service pages by. | `packages/harness-bridge/src/pi/wire/operations.ts:58` |
| [`decodeFrameOrNull`](src/pi/wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` |
| [`defaultStateDir`](src/pi/wire/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/wire/paths.ts:30-32` |
| [`encodeFrame`](src/pi/wire/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` |
| [`pageOf`](src/values.ts.md#interface-pageOf) | function | ×1 | ×2 | One page of `items`: from the `cursor`'s offset (default 0), `limit` items (default all). | `packages/harness-bridge/src/values.ts:30-36` |
| [`servicePaths`](src/pi/wire/paths.ts.md#interface-servicePaths) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:39-48` |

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
