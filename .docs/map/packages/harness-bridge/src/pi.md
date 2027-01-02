# `packages/harness-bridge/src/pi`

The Pi adapter of harness-bridge: lets a program run, follow and read sessions of the Pi coding agent.

harness-bridge drives any coding agent through one common engine interface, and this is its version for Pi. Sessions run in a long-lived background service, one per state directory, so they outlive the program that started them, unless that program is a systemd unit whose stop ends every process of the unit or asked for a service of its own, which ends with its process group. A session with an agent definition loads that definition and, from the user's own Pi setup, only the login, model files, managed binaries and what the definition lists; a session started in a terminal keeps loading what a terminal Pi loads. Unless a definition switches it off, also for sessions without a definition, the session's shell commands find no secret-like or unlisted environment variable: `launch.ts` names those to the Pi process, which keeps them, and the shell tool of `shellDescriptionExtension.ts` removes them from each command. That tool takes the place of Pi's built-in `bash` and, while variables are withheld, of another extension's `bash` too; this is no sandbox. The sign-ins to model providers and to connectors (MCP servers that agents name) live here too and use Pi's own login files.

A program connects through `index.ts`; `client.ts` starts the service if none runs and swaps an outdated one once it is idle, unless the program asked to use only a running service. Client and service share the declarations in `wire/`, and `engine.ts` forwards operations to the handlers in `service/`. Pi's session files are the record of conversations: `piExtension.ts`, loaded inside Pi, writes the records that place messages into turns, `transcriptItems.ts` maps file and live stream alike into items, and `catalogue.ts` reads a session's last turn state from its file for the listing; both of these readers decide how a turn ended by the one rule in `turnEnd.ts`. Callbacks of the embedding program run on its side of the connection (`runHooks.ts`).

## Boundaries

- The extension files Pi loads by path run in Pi's own process: each is copied alone into the state dir, so it imports no file of this project; `piExtension.ts` and `shellDescriptionExtension.ts` also import Pi's packages only lazily, since the service imports them for their constants
- A connecting program loads this directory's client files and `wire/`, none of `service/`; `extraModules.ts` takes only types from it
- Pi's SDK and MCP package load on first use, never at import, since every engine client imports the login modules

## Where to change

- Accept or refuse another setting in a Pi session's agent definition: `packages/harness-bridge/src/pi/agentDir.ts`, `packages/harness-bridge/src/pi/definition.ts`, `packages/harness-bridge/src/pi/launch.ts`
- Add an operation to the Pi engine: `packages/harness-bridge/src/pi/engine.ts`, `packages/harness-bridge/src/pi/service`, `packages/harness-bridge/src/pi/wire/operations.ts`
- Record something new in the session file from inside Pi, or show another kind of Pi record: `packages/harness-bridge/src/pi/ids.ts`, `packages/harness-bridge/src/pi/piExtension.ts`, `packages/harness-bridge/src/pi/sessionFile.ts`, `packages/harness-bridge/src/pi/transcriptItems.ts`
- Change when a stored or live turn counts as ended or failed: `packages/harness-bridge/src/pi/catalogue.ts`, `packages/harness-bridge/src/pi/transcriptItems.ts`, `packages/harness-bridge/src/pi/turnEnd.ts`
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
| [`connectorLogins.ts`](pi/connectorLogins.ts.md)                     | Keeps the sign-ins to MCP servers in the login file shared with Pi and sends requests with them. |
| [`connectorSignIn.ts`](pi/connectorSignIn.ts.md)                     | Obtains a new login for an MCP server from the owner, by a key or in the browser. |
| [`contextBreakdown.ts`](pi/contextBreakdown.ts.md)                   | Splits a session's used context tokens into parts, estimated or as Pi's context-usage extension reports them. |
| [`contextEdits.ts`](pi/contextEdits.ts.md)                           | Turns Pi's records of folded or pruned context into transcript items that show what was summarized away. |
| [`definition.ts`](pi/definition.ts.md)                               | Checks whether Pi can run an agent definition exactly as written and resolves it into the parts a launch needs. |
| [`engine.ts`](pi/engine.ts.md)                                       | The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service. |
| [`extraModules.ts`](pi/extraModules.ts.md)                           | Loads the extra modules a Pi service launch names, which add service methods or operation groups. |
| [`ids.ts`](pi/ids.ts.md)                                             | Encodes and decodes the Pi engine's ids for turns, checkpoints and images, and makes the ids of message items. |
| [`index.ts`](pi/index.ts.md)                                         | Public entry of the Pi adapter: connects a program to the Pi service and offers Pi's logins. |
| [`launch.ts`](pi/launch.ts.md)                                       | Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources. |
| [`marks.ts`](pi/marks.ts.md)                                         | Stores which Pi sessions are archived, pinned or hidden, in one file of the service's state dir. |
| [`mcpAuthFile.ts`](pi/mcpAuthFile.ts.md)                             | Reads and writes the file of MCP logins that is shared with every Pi of the user's agent dir. |
| [`piExtension.ts`](pi/piExtension.ts.md)                             | Pi extension the service loads into its Pi processes to mark turns, inject context, rewind and ask side questions. |
| [`piProcess.ts`](pi/piProcess.ts.md)                                 | Runs one Pi process: sends it JSON commands, passes on its events, measures its resource use and shuts it down. |
| [`properLockfile.d.ts`](pi/properLockfile.d.ts.md)                   | Type declaration for the file locking library `proper-lockfile`, limited to what the MCP login file needs. |
| [`providerLogins.ts`](pi/providerLogins.ts.md)                       | Signs the owner in to Pi's model providers, and to a further Claude subscription whose login goes to the caller. |
| [`runHooks.ts`](pi/runHooks.ts.md)                                   | Runs a program's callbacks on a Pi session: at a run's end, before tool calls and between steps. |
| [`sessionFile.ts`](pi/sessionFile.ts.md)                             | Parses a Pi session file into its header and entries and picks out the conversation branch that is active. |
| [`shellDescriptionExtension.ts`](pi/shellDescriptionExtension.ts.md) | Replaces the shell tool of engine sessions: commands get a title input and can be kept from seeing secret variables. |
| [`structuredOutput.ts`](pi/structuredOutput.ts.md)                   | Lets a program get JSON of a given schema from a Pi agent: writes the request into the prompt and checks the answer. |
| [`toolHookExtension.ts`](pi/toolHookExtension.ts.md)                 | Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook. |
| [`transcriptItems.ts`](pi/transcriptItems.ts.md)                     | Turns a Pi conversation into turns, transcript items and model requests, alike for stored files and live streaming. |
| [`turnEnd.ts`](pi/turnEnd.ts.md)                                     | The one rule for how a turn of a Pi conversation ended. |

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
| [`stopService`](pi/client.ts.md#interface-stopService) | function | ×2 | ×2 | Stops the service and waits until its process is gone; returns at once when none runs or it is stopping already. | `packages/harness-bridge/src/pi/client.ts:239-250` |
| [`CORE_METHODS`](pi/wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×1 | Never change their shape: clients of any version replace an older service through them. | `packages/harness-bridge/src/pi/wire/protocol.ts:33-39` |
| [`ClientFrame`](pi/wire/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:62-65` |
| [`LineSplitter`](pi/wire/protocol.ts.md#interface-LineSplitter) | class | ×1 | ×1 | Splits a stream of text chunks into its lines, holding a partial last one until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:117-127` |
| [`MODEL_REQUEST_METHODS`](pi/wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:224-226` |
| [`PROTOCOL_VERSION`](pi/wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised when a method is removed or its shape or the events of a scope change; a new method needs no raise. By it a… | `packages/harness-bridge/src/pi/wire/protocol.ts:30` |
| [`SESSION_METHODS`](pi/wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×2 | What a service answers whatever its operation groups. | `packages/harness-bridge/src/pi/wire/operations.ts:72-80` |
| [`ServiceInfo`](pi/wire/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:41-51` |
| [`SessionPageInput`](pi/wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | `cursor`: how many items to skip. | `packages/harness-bridge/src/pi/wire/operations.ts:48` |
| [`decodeFrameOrNull`](pi/wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:79-86` |
| [`defaultStateDir`](pi/wire/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:22-24` |
| [`encodeFrame`](pi/wire/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:74-76` |
| [`servicePaths`](pi/wire/paths.ts.md#interface-servicePaths) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/paths.ts:30-39` |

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

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
