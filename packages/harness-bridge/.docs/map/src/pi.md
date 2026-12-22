# `src/pi`

The Pi engine: answers the Engine contract on Pi's own session files through a service holding Pi RPC processes.

Pi's .jsonl session files are the only copy of a conversation: the catalogue reads them, the service starts one `pi --mode rpc` process per session on demand and feeds its events into a live conversation. The engine's own extension (piExtension.ts) is loaded into every Pi process, and also moves the session tree's leaf for a rewind; the tool hook extension (toolHookExtension.ts) only into those of sessions created with `beforeTool`, which it gates. Turns, transcript items and the catalogue's per-session facts are a function of a file's active branch (the path from the root to the last entry), so a rewind's abandoned turns never show. The client side (client.ts, engine.ts, runHooks.ts) talks to a detached service process over a unix socket; the service lives in service/. runHooks.ts registers a connection's run hooks, and a `createSession` whose hook registration fails deletes the new session again, so it answers a hooked session or leaves none.

## Boundaries

- Consumers import only the package's contract, never Pi types
- piExtension.ts and toolHookExtension.ts are loaded by Pi outside this package's module graph and must stay import-free

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`service/`](pi/service.md)                          | The detached Pi service process: sessions, Pi process lifecycle, durable event log and one module per operation group. |
| [`agentDir.ts`](pi/agentDir.ts.md)                   | Rebuilds a session's own Pi agent dir (mcp.json, links to user files, optional settings.json) at every Pi start. |
| [`catalogue.ts`](pi/catalogue.ts.md)                 | Maps a Pi session id to its file and answers what each session file alone tells, incrementally indexed. |
| [`client.ts`](pi/client.ts.md)                       | Client side of the Pi service: finds or starts the detached service of a stateDir and speaks its socket protocol. |
| [`contextEdits.ts`](pi/contextEdits.ts.md)           | Maps pi-context-prune's fold and prune custom_message records to context_folded / context_pruned transcript items. |
| [`definition.ts`](pi/definition.ts.md)               | Decides whether Pi can apply an agent definition and resolves it into the parts a Pi launch passes. |
| [`engine.ts`](pi/engine.ts.md)                       | The Pi engine's `Engine` on one service connection, delegating each operation to a fixed service method. |
| [`files.ts`](pi/files.ts.md)                         | File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files. |
| [`ids.ts`](pi/ids.ts.md)                             | Encodes and decodes the engine's TurnId, CheckpointId, transcript item ids and ImageId. |
| [`index.ts`](pi/index.ts.md)                         | Public entry `harness-bridge/pi`: validates options and returns a PiEngine on a connection to the state dir's service. |
| [`launch.ts`](pi/launch.ts.md)                       | Builds the command, argv, environment and cwd of one session's Pi process, rebuilding its launch files. |
| [`marks.ts`](pi/marks.ts.md)                         | Stores a Pi session's archived and pinned marks in stateDir, with their read side, write side and forgetting. |
| [`piExtension.ts`](pi/piExtension.ts.md)             | The engine's own Pi extension in every Pi process: turn marker, turn-handled record, steer mark, injections, rewind. |
| [`piProcess.ts`](pi/piProcess.ts.md)                 | The engine's own client for one `pi --mode rpc` child: spawn, id-correlated requests, raw events, group shutdown. |
| [`runHooks.ts`](pi/runHooks.ts.md)                   | Client-side run hooks of one Pi engine connection: onRunEnd, onUsage and beforeTool fed by events and long polls. |
| [`sessionFile.ts`](pi/sessionFile.ts.md)             | Pure reader of a Pi session file's text: header, entries and the active branch, with hand-declared Pi entry types. |
| [`structuredOutput.ts`](pi/structuredOutput.ts.md)   | Pure logic for structured output: appends a JSON-schema request to a prompt and validates the final assistant text. |
| [`toolHookExtension.ts`](pi/toolHookExtension.ts.md) | Pi extension that puts each gated tool call to the service and blocks it unless the service allows it. |
| [`transcriptItems.ts`](pi/transcriptItems.ts.md)     | The one mapping of a Pi conversation to turns, transcript items, turn results and images, for stored and live paths. |

## Entry points

- [`src/pi/index.ts`](pi/index.ts.md) — connectPi

## Imports from

- [`src/`](../src.md)
- [`src/places/`](places.md)
