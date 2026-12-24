# `packages/harness-bridge/src/pi`

?

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`service/`](pi/service.md)                          | ? |
| [`agentDir.ts`](pi/agentDir.ts.md)                   | Builds a private Pi config directory per session, so Pi loads only what the session's agent definition allows. |
| [`catalogue.ts`](pi/catalogue.ts.md)                 | Index of all Pi sessions on disk: finds each session's file and reads its title, model, times and last turn state. |
| [`client.ts`](pi/client.ts.md)                       | Client of the background Pi service: connects by unix socket, starts or replaces the service, calls it, reads events. |
| [`contextEdits.ts`](pi/contextEdits.ts.md)           | Turns Pi's records of folded or pruned context into transcript items that show what was summarized away. |
| [`definition.ts`](pi/definition.ts.md)               | Checks whether Pi can run an agent definition exactly as written and resolves it into the parts a launch needs. |
| [`engine.ts`](pi/engine.ts.md)                       | The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service. |
| [`files.ts`](pi/files.ts.md)                         | File helpers of the Pi engine: atomic writes, reads that tolerate missing files, and detecting changed or grown files. |
| [`ids.ts`](pi/ids.ts.md)                             | The only place that encodes and decodes the Pi engine's ids for turns, checkpoints, transcript items and images. |
| [`index.ts`](pi/index.ts.md)                         | Public entry of the Pi engine: checks the given directories and connects a program to the Pi service. |
| [`launch.ts`](pi/launch.ts.md)                       | Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources. |
| [`marks.ts`](pi/marks.ts.md)                         | Stores which Pi sessions are archived or pinned, in one file of the service's state dir. |
| [`piExtension.ts`](pi/piExtension.ts.md)             | Pi extension the service loads into its Pi processes to mark turns, inject context and rewind conversations. |
| [`piProcess.ts`](pi/piProcess.ts.md)                 | Runs one Pi process and talks to it: sends JSON commands, matches responses, passes on events, shuts it down. |
| [`runHooks.ts`](pi/runHooks.ts.md)                   | Runs a program's callbacks on a Pi session: when a run ends, as usage grows, and before each tool call. |
| [`sessionFile.ts`](pi/sessionFile.ts.md)             | Parses a Pi session file into its header and entries and picks out the conversation branch that is active. |
| [`structuredOutput.ts`](pi/structuredOutput.ts.md)   | Lets a program get JSON of a given schema from a Pi turn: writes the request into the prompt and checks the answer. |
| [`toolHookExtension.ts`](pi/toolHookExtension.ts.md) | Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook. |
| [`transcriptItems.ts`](pi/transcriptItems.ts.md)     | Turns a Pi conversation into turns and transcript items, the same way for stored files and for live streaming. |

## Entry points

- [`packages/harness-bridge/src/pi/index.ts`](pi/index.ts.md) — Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Imported by

- [`packages/agent-factory/src/task/`](../../agent-factory/src/task.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](pi/client.ts.md#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:155-166` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
