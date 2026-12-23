# `packages/harness-bridge/src/pi`

?

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`service/`](pi/service.md)                          | ? |
| [`agentDir.ts`](pi/agentDir.ts.md)                   | Builds the Pi agent dir of one session with a setup, from scratch at every start of its Pi process. |
| [`catalogue.ts`](pi/catalogue.ts.md)                 | Session catalogue: the one place that maps a Pi `SessionId` to its session file and answers what each session file… |
| [`client.ts`](pi/client.ts.md)                       | Client of the Pi service over a unix socket; starts the service detached when none runs. |
| [`contextEdits.ts`](pi/contextEdits.ts.md)           | Maps pi-context-prune fold and prune custom messages of a Pi session file into context_folded and context_pruned items. |
| [`definition.ts`](pi/definition.ts.md)               | Validates a definition for pi-bare and resolves it into the prompt, tools, skills, MCP servers and extras for a launch. |
| [`engine.ts`](pi/engine.ts.md)                       | The Engine of the Pi engine: every operation is one named call to the Pi service over a connection. |
| [`files.ts`](pi/files.ts.md)                         | File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files. |
| [`ids.ts`](pi/ids.ts.md)                             | The Pi engine's ids: `TurnId`, `CheckpointId`, transcript item ids and `ImageId`, encoded and decoded only here. |
| [`index.ts`](pi/index.ts.md)                         | Entry harness-bridge/pi: connectPi, the Pi engine's constructor. |
| [`launch.ts`](pi/launch.ts.md)                       | Describes how to start the Pi process of one session: command, argv, environment and working directory. |
| [`marks.ts`](pi/marks.ts.md)                         | A session's marks (archived, pinned): their storage in `stateDir`, the read side the service lays over the catalogue's… |
| [`piExtension.ts`](pi/piExtension.ts.md)             | The Pi engine's own Pi extension, loaded into every Pi process the service starts (`--extension &lt;this file>`). |
| [`piProcess.ts`](pi/piProcess.ts.md)                 | One Pi process in RPC mode (`pi --mode rpc`): LF-delimited JSON commands on its stdin, responses and events on its… |
| [`runHooks.ts`](pi/runHooks.ts.md)                   | Client-side run hooks of one Pi engine connection, built on the engine's own events, transcript and service long polls. |
| [`sessionFile.ts`](pi/sessionFile.ts.md)             | Reading a Pi session file: its header, its entries and the active branch, as Pi 1.11 writes them (contract pi-facts). |
| [`structuredOutput.ts`](pi/structuredOutput.ts.md)   | Structured output of the Pi engine, pure: how a turn asks the agent for a JSON value and how the turn's result is read… |
| [`toolHookExtension.ts`](pi/toolHookExtension.ts.md) | Pi extension file loaded into gated Pi-engine sessions that puts each tool call to the service for a decision. |
| [`transcriptItems.ts`](pi/transcriptItems.ts.md)     | The one mapping of a Pi conversation to turns and transcript items, shared by the stored path (a session file's active… |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Imported by

- [`packages/agent-factory/src/task/`](../../agent-factory/src/task.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](pi/client.ts.md#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:153-164` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:153-164` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
