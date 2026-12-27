# `packages/harness-bridge/src/pi`

The Pi adapter of harness-bridge: lets a program run, follow and read sessions of the Pi coding agent.

harness-bridge drives any coding agent through one common engine interface, and this is its version for Pi. Sessions run in a long-lived background service, one per state directory, so they outlive the program that started them, unless that program is a systemd unit whose stop ends every process of the unit or asked for a service of its own, which ends with its process group. A session with an agent definition (its prompt, tools, skills and MCP servers) loads that definition and, from the user's own Pi setup, only the login, model files, managed binaries and what the definition lists; a session started in a terminal keeps loading what a terminal Pi loads.

A program connects through `index.ts`; the client starts the service if none runs and swaps an outdated one once it is idle, unless the program asked to use only a service another process starts. Client and service share the declarations in `wire/`, and a connecting program loads none of `service/`. The engine forwards operations to the service, which runs one Pi process per live session and, for a session with a definition, checks it and rebuilds a private Pi config folder before each start. An MCP server that needs a login is not named there by its own address: the session reaches it through a relay in the service, which adds the login, while a server started as a command gets its key in that folder's MCP config. Pi's session files are the record of conversations, and the service's event log stores their items a second time as events: an extension loaded into Pi adds turn and rewind records to the session file, while its answers to side questions go to a separate file. Stored files and live streams pass through the same transcript mapping, so a finished message gives identical items from both. Callbacks of the embedding program run on its own side of the connection, and a tool call that needs approval is blocked when the callback fails. Apart from sessions and the service, `providerLogins.ts` signs the user in to and out of Pi's model providers through Pi's SDK, in the calling process and on Pi's own login file; adding a further Claude subscription there touches no file of Pi and hands the login to the caller. `connectorLogins.ts` keeps the logins of connectors (MCP servers defined once and named by agents) in Pi's `mcp-auth.json`: it signs the owner in with a key or in the browser and adds the login to a request, renewing it under the lock that a Pi in a terminal takes too.

## Boundaries

- The extension files Pi loads by path run in Pi's own process and import nothing from this package: `toolHookExtension.ts` imports nothing, `piExtension.ts` and `shellDescriptionExtension.ts` at runtime only Pi's own packages and Node modules

## Where to change

- Accept or refuse another setting in a Pi session's agent definition: `packages/harness-bridge/src/pi/agentDir.ts`, `packages/harness-bridge/src/pi/definition.ts`, `packages/harness-bridge/src/pi/launch.ts`
- Add an operation to the Pi engine: `packages/harness-bridge/src/pi/engine.ts`, `packages/harness-bridge/src/pi/service`, `packages/harness-bridge/src/pi/wire/operations.ts`
- Record something new in the session file from inside Pi, or show another kind of Pi record in the transcript: `packages/harness-bridge/src/pi/ids.ts`, `packages/harness-bridge/src/pi/piExtension.ts`, `packages/harness-bridge/src/pi/sessionFile.ts`, `packages/harness-bridge/src/pi/transcriptItems.ts`
- Change how a side question or handoff is asked, or how its JSON answer is checked: `packages/harness-bridge/src/pi/engine.ts`, `packages/harness-bridge/src/pi/piExtension.ts`, `packages/harness-bridge/src/pi/service`, `packages/harness-bridge/src/pi/structuredOutput.ts`
- Change which tool calls wait for a program's approval: `packages/harness-bridge/src/pi/runHooks.ts`, `packages/harness-bridge/src/pi/toolHookExtension.ts`
- Change how a read-only session is kept from writing to its workspace: `packages/harness-bridge/src/pi/launch.ts`, `packages/harness-bridge/src/pi/piProcess.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`service/`](pi/service.md)                                          | The background service that runs Pi agent sessions and serves them to applications over a local socket. |
| [`wire/`](pi/wire.md)                                                | What the Pi client and the background Pi service agree on: operations, message format, socket path and launch settings. |
| [`agentDir.ts`](pi/agentDir.ts.md)                                   | Builds a private Pi config directory per session, so Pi loads only what the session's agent definition allows. |
| [`catalogue.ts`](pi/catalogue.ts.md)                                 | Index of all Pi sessions on disk: finds each session's file and reads its title, model, times and last turn state. |
| [`client.ts`](pi/client.ts.md)                                       | Client of the background Pi service: connects by unix socket, starts or replaces the service, calls it, reads events. |
| [`connectorLogins.ts`](pi/connectorLogins.ts.md)                     | The connector logins of Pi (contract `wave-agent-library-specification-237`): `ConnectorLogins` for the program that… |
| [`connectorSignIn.ts`](pi/connectorSignIn.ts.md)                     | Signs the owner in to a connector and answers the login, which `connectorLogins.ts` stores: with a key, or in the… |
| [`contextEdits.ts`](pi/contextEdits.ts.md)                           | Turns Pi's records of folded or pruned context into transcript items that show what was summarized away. |
| [`definition.ts`](pi/definition.ts.md)                               | Checks whether Pi can run an agent definition exactly as written and resolves it into the parts a launch needs. |
| [`engine.ts`](pi/engine.ts.md)                                       | The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service. |
| [`extraModules.ts`](pi/extraModules.ts.md)                           | Loads the extra modules a launch names (`ServiceLaunch.extraModules`; only tests name any): the service registers what… |
| [`files.ts`](pi/files.ts.md)                                         | File helpers of the Pi engine: atomic writes, reads that tolerate missing files, and detecting changed or grown files. |
| [`ids.ts`](pi/ids.ts.md)                                             | Encodes and decodes the Pi engine's ids for turns, checkpoints and images, and makes the ids of message items. |
| [`index.ts`](pi/index.ts.md)                                         | Public entry of the Pi adapter: connects a program to the Pi service and offers Pi's logins. |
| [`launch.ts`](pi/launch.ts.md)                                       | Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources. |
| [`marks.ts`](pi/marks.ts.md)                                         | Stores which Pi sessions are archived or pinned, in one file of the service's state dir. |
| [`mcpAuthFile.ts`](pi/mcpAuthFile.ts.md)                             | Pi's store of MCP logins, `mcp-auth.json` in the user's agent dir, shared with every Pi of that dir. |
| [`piExtension.ts`](pi/piExtension.ts.md)                             | Pi extension the service loads into its Pi processes to mark turns, inject context, rewind and ask side questions. |
| [`piProcess.ts`](pi/piProcess.ts.md)                                 | Runs one Pi process: sends it JSON commands, passes on its events, measures its resource use and shuts it down. |
| [`properLockfile.d.ts`](pi/properLockfile.d.ts.md)                   | The part of `proper-lockfile` that `mcpAuthFile.ts` uses: the package ships no types. |
| [`providerLogins.ts`](pi/providerLogins.ts.md)                       | The login kinds over Pi's model providers (contracts `sign-in`, `pi-provider-logins`, `claude-account`): `provider`,… |
| [`runHooks.ts`](pi/runHooks.ts.md)                                   | Runs a program's callbacks on a Pi session: at a run's end, as usage grows, before tool calls and between steps. |
| [`sessionFile.ts`](pi/sessionFile.ts.md)                             | Parses a Pi session file into its header and entries and picks out the conversation branch that is active. |
| [`shellDescriptionExtension.ts`](pi/shellDescriptionExtension.ts.md) | Adds a short description input to the shell tool of engine sessions, so clients can title each command. |
| [`structuredOutput.ts`](pi/structuredOutput.ts.md)                   | Lets a program get JSON of a given schema from a Pi agent: writes the request into the prompt and checks the answer. |
| [`toolHookExtension.ts`](pi/toolHookExtension.ts.md)                 | Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook. |
| [`transcriptItems.ts`](pi/transcriptItems.ts.md)                     | Turns a Pi conversation into turns, transcript items and model requests, alike for stored files and live streaming. |

## Entry points

- [`packages/harness-bridge/src/pi/index.ts`](pi/index.ts.md) — Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Imported by

- [`packages/agent-factory/scripts/`](../../agent-factory/scripts.md)
- [`packages/agent-factory/src/base/`](../../agent-factory/src/base.md)
- [`packages/agent-factory/src/scenarios/`](../../agent-factory/src/scenarios.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](pi/client.ts.md#interface-stopService) | function | ×3 | ×3 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. A service that is… | `packages/harness-bridge/src/pi/client.ts:271-282` |
| [`CORE_METHODS`](pi/wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` |
| [`ClientFrame`](pi/wire/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` |
| [`LineSplitter`](pi/wire/protocol.ts.md#interface-LineSplitter) | class | ×1 | ×1 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` |
| [`MODEL_REQUEST_METHODS`](pi/wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:279-281` |
| [`PROTOCOL_VERSION`](pi/wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/wire/protocol.ts:40` |
| [`SESSION_METHODS`](pi/wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×2 | What the sessions themselves answer, in no operation group. | `packages/harness-bridge/src/pi/wire/operations.ts:83-91` |
| [`ServiceInfo`](pi/wire/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` |
| [`SessionPageInput`](pi/wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | A page of a session's list, by the offset cursor the service pages by. | `packages/harness-bridge/src/pi/wire/operations.ts:58` |
| [`decodeFrameOrNull`](pi/wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` |
| [`defaultStateDir`](pi/wire/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/wire/paths.ts:30-32` |
| [`encodeFrame`](pi/wire/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` |
| [`servicePaths`](pi/wire/paths.ts.md#interface-servicePaths) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:39-48` |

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

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:39-48` · function · ×1 files · ×1 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
