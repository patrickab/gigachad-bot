# Module map

?

## Tree

```text
.
├── .gitignore                       ?
├── AGENTS.md                        ?
├── README.md                        ?
├── bun.lock                         ?
├── docs/                            ?
│   └── pi-engine-audit.md           ?
├── factory.yaml                     ?
├── package.json                     ?
├── src/                             ?
│   ├── conformance/                 The bun:test suites an engine adapter must pass, run against a ConformanceSubject through the Engine contract only.
│   │   ├── browser.ts               Conformance suite: the stream of the browser a session's agent drives.
│   │   ├── capabilities.ts          Conformance suite: every operation gated by an undeclared capability rejects unsupported with that capability.
│   │   ├── checkpoints.ts           Conformance suite for checkpoints, rewind, fork and diff over file-writing turns.
│   │   ├── commands.ts              Conformance suite: listing and running a session's harness commands; runs only when the subject's harness declares…
│   │   ├── contextBreakdown.ts      Conformance suite: `contextBreakdown` splits a session's used tokens into the parts of its agent definition and the…
│   │   ├── contextEdits.ts          Conformance suite for context_folded and context_pruned items, live and stored.
│   │   ├── contextInjection.ts      Conformance suite: context blocks reach the prompt at a turn start and with a steer; user items show only sent text.
│   │   ├── contextUsage.ts          Conformance suite: `contextUsage` answers zero tokens before any turn and used tokens after one, the session's event…
│   │   ├── definitions.ts           Conformance suite: a session's harness starts with exactly the agent definition it was created from.
│   │   ├── dialogs.ts               Conformance suite: extension dialogs. A dialog the harness asks arrives as `dialog.requested`, is listed by…
│   │   ├── events.ts                Conformance suite for live and resumable event streams in session and all scopes.
│   │   ├── harnesses.ts             Conformance suite: the engine lists the subject's harness with the subject's model, and no listed harness declares a…
│   │   ├── index.ts                 Public entry that registers every conformance suite against one ConformanceSubject.
│   │   ├── injectedContext.ts       Conformance suite: injecting context for a session's agent (`injectContext`, `idleContext`). Not to be confused with…
│   │   ├── modelSwitch.ts           Conformance suite: changing a session's model and thinking level with `setModel`; runs only when the subject's harness…
│   │   ├── notices.ts               Conformance suite: a harness notice is a notice item, live and stored, never a native item.
│   │   ├── pendingMessages.ts       Conformance suite for pendingMessages and pending.updated events of queued follow-ups and held steers.
│   │   ├── removeTurn.ts            Conformance suite for removeTurn on a harness declaring checkpoints.
│   │   ├── runHooks.ts              Conformance suite for run hooks: onRunEnd, onUsage, attachHooks and beforeTool path guarding.
│   │   ├── sessionDeletion.ts       Conformance suite for deleteSession on a running session with a written file and an optional fork.
│   │   ├── sessionImport.ts         Conformance suite for importNative: idle session on a copy, turns continue on it, given file unchanged.
│   │   ├── sessionListing.ts        Conformance suite: `list` (order, paging, filters), `archive` and `pin` (flags in `getSession` and `list`) and `search`…
│   │   ├── sessionResync.ts         Conformance suite for resyncNative on imported sessions.
│   │   ├── setAgent.ts              Conformance suite: replacing a session's agent definition (`setAgent`).
│   │   ├── statusItems.ts           Conformance suite: `status` items a harness declaring `statusItems` emits, live and in the transcript. A key's first…
│   │   ├── structuredOutput.ts      Conformance suite: a turn sent with an output schema ends with the typed value, or fails `output_invalid` /…
│   │   ├── subagents.ts             Conformance suite: a harness's own subagent shows in the spawning session as a `subagent` item, in the stored…
│   │   ├── subject.ts               Describes what a conformance suite runs against and shares the per-suite engine connection and event reader.
│   │   ├── toolServer.ts            Conformance suite for the tool server kit end to end: role-granted MCP tools, refusal, wake and UI-only output.
│   │   ├── transcript.ts            Conformance suite: `transcript` reads a session's items oldest first with their turns, tool calls paired with their…
│   │   ├── turnControl.ts           Conformance suite for interrupt, send during a turn, steer and queue deliveries.
│   │   ├── turns.ts                 Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says. A…
│   │   └── usage.ts                 Conformance suite: the subscription meters of a harness; runs only when the subject's harness declares `usage`.
│   ├── contextBreakdown.ts          The one mapping of a session's used tokens onto the parts of a context breakdown (`contextBreakdown`, capability…
│   ├── contract.ts                  The engine contract: every type consumers and adapters compile against, EngineError, and the PiExtras path rules.
│   ├── index.ts                     harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine. This entry (`harness-bridge`)…
│   ├── pi/                          The Pi engine: answers the Engine contract on Pi's own session files through a service holding Pi RPC processes.
│   │   ├── agentDir.ts              Rebuilds a session's own Pi agent dir (mcp.json, links to user files, optional settings.json) at every Pi start.
│   │   ├── catalogue.ts             Maps a Pi session id to its file and answers what each session file alone tells, incrementally indexed.
│   │   ├── client.ts                Client side of the Pi service: finds or starts the detached service of a stateDir and speaks its socket protocol.
│   │   ├── contextEdits.ts          Maps pi-context-prune's fold and prune custom_message records to context_folded / context_pruned transcript items.
│   │   ├── definition.ts            Decides whether Pi can apply an agent definition and resolves it into the parts a Pi launch passes.
│   │   ├── engine.ts                The Pi engine's `Engine` on one service connection, delegating each operation to a fixed service method.
│   │   ├── files.ts                 File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files.
│   │   ├── ids.ts                   Encodes and decodes the engine's TurnId, CheckpointId, transcript item ids and ImageId.
│   │   ├── index.ts                 Public entry `harness-bridge/pi`: validates options and returns a PiEngine on a connection to the state dir's service.
│   │   ├── launch.ts                Builds the command, argv, environment and cwd of one session's Pi process, rebuilding its launch files.
│   │   ├── marks.ts                 Stores a Pi session's archived and pinned marks in stateDir, with their read side, write side and forgetting.
│   │   ├── piExtension.ts           The engine's own Pi extension in every Pi process: turn marker, turn-handled record, steer mark, injections, rewind.
│   │   ├── piProcess.ts             The engine's own client for one `pi --mode rpc` child: spawn, id-correlated requests, raw events, group shutdown.
│   │   ├── runHooks.ts              Client-side run hooks of one Pi engine connection: onRunEnd, onUsage and beforeTool fed by events and long polls.
│   │   ├── service/                 The detached Pi service process: sessions, Pi process lifecycle, durable event log and one module per operation group.
│   │   │   ├── checkpoints.ts       Operation group of checkpoints, rewind and removeTurn: checkpoints come from the file, rewinds move the leaf in Pi.
│   │   │   ├── commands.ts          Lists a session's harness commands from Pi's `get_commands` and runs them, extension commands at once.
│   │   │   ├── contextEdits.ts      Declares the contextFold and contextPrune capabilities; registers no method.
│   │   │   ├── contextUsage.ts      Operation group of contextUsage and contextBreakdown: used tokens from the conversation, window from Pi's model list.
│   │   │   ├── dialogs.ts           Turns Pi's extension_ui_request events into dialogs, status items and notices, and sends the answers back.
│   │   │   ├── eventLog.ts          The Pi service's durable per-session and all-sessions event log with cursors and subscriptions.
│   │   │   ├── fork.ts              Operation group of `fork`: writes a session's fork as a new Pi session file cut at a turn's end and announces it.
│   │   │   ├── images.ts            Operation group answering image(ImageId) from the session's conversation.
│   │   │   ├── injectedContext.ts   Injects context into a running or idle session as a custom message through the engine's extension command.
│   │   │   ├── lifecycle.ts         Closes idle Pi processes of the Pi service and recovers from a crashed Pi process or a crashed service
│   │   │   ├── liveSession.ts       One session's running Pi process in the service: its kept conversation, active turn and live Pi events.
│   │   │   ├── main.ts              Entry of the detached Pi service process, started by client.ts with the ServiceLaunch as JSON argv.
│   │   │   ├── marks.ts             Operation group for archive and pin: stores the mark in stateDir and announces the session.
│   │   │   ├── modelSwitch.ts       Changes a session's model and thinking level, through Pi when it runs, else by appending to the session file.
│   │   │   ├── models.ts            Lists the models Pi offers, with thinking levels derived per model, by asking a short-lived Pi process.
│   │   │   ├── outsideWriters.ts    Linux /proc heuristic deciding whether a Pi process outside the service holds a session (the open_elsewhere refusal).
│   │   │   ├── paths.ts             Pure path rules of a Pi service's state dir and unix socket, and the path-inside-directory check.
│   │   │   ├── protocol.ts          Wire format between client and service: one JSON frame per line, core method names, protocol version.
│   │   │   ├── runUsage.ts          Long-poll operation group giving a running turn's live token usage to the client's onUsage hook.
│   │   │   ├── search.ts            Operation group of session search: first matching user or assistant text per session, newest first, no index.
│   │   │   ├── server.ts            The long-lived service: unix-socket server with core methods, event-log subscriptions and the per-session writer locks.
│   │   │   ├── sessionDeletion.ts   Operation group of `deleteSession` (capability `delete`): the only operation that removes a Pi session file.
│   │   │   ├── sessionMethods.ts    Registers the session methods and lists every operation group of the Pi service.
│   │   │   ├── sessions.ts          The Pi service's session state: create, list, transcript, turn start, removal and the hooks operation groups build on.
│   │   │   ├── setAgent.ts          Operation group of setAgent: stores a session's new setup and closes its idle Pi process so the next turn loads it
│   │   │   ├── structuredOutput.ts  Empty operation group that only declares the structuredOutput capability; the work is done elsewhere.
│   │   │   ├── toolHooks.ts         Service group for beforeTool: stores a session's tool gate and holds the tool calls Pi waits on until a client decides.
│   │   │   ├── turnControl.ts       Pi service's turn control: send with delivery modes, interrupt, pending messages and the engine-held follow-up queue.
│   │   │   ├── usageMeters.ts       Operation group of usage meters: pi-bare has none, so it answers an empty list.
│   │   │   └── writerLock.ts        Per-session in-service queue that serialises every write to a session file and checks for an outside Pi holding it.
│   │   ├── sessionFile.ts           Pure reader of a Pi session file's text: header, entries and the active branch, with hand-declared Pi entry types.
│   │   ├── structuredOutput.ts      Pure logic for structured output: appends a JSON-schema request to a prompt and validates the final assistant text.
│   │   ├── toolHookExtension.ts     Pi extension that puts each gated tool call to the service and blocks it unless the service allows it.
│   │   └── transcriptItems.ts       The one mapping of a Pi conversation to turns, transcript items, turn results and images, for stored and live paths.
│   ├── places/                      ?
│   │   ├── layer.ts                 `PlaceLayer`: one place file's (or the thread deviations') contribution with every path resolved (contract…
│   │   ├── layerFile.ts             Place files and role files read into `PlaceLayer` values (contract `places-internals`, format of contract `places`).…
│   │   ├── merge.ts                 The one place where place layers become a definition (contract `places`, "Merge rules" and "Provenance"; shapes of…
│   │   ├── piAgentDir.ts            The user's Pi agent dir (contract `places`): where Pi keeps its settings, extensions and prompts. Pure apart from…
│   │   ├── projectFile.ts           The project place (contract `places`): which `.agents/place.md` applies to a cwd, read as committed on the default…
│   │   ├── resolvePlace.ts          `resolvePlace` (contract `places`): gathers a thread's layers, merges them and stamps the result with its config…
│   │   └── types.ts                 Public types and `PlaceError` of contract `places`: place layers, thread deviations, the resolved place with its…
│   ├── roles/                       ?
│   │   ├── loadRole.ts              `loadRole`: reads a `<name>.role.md` file into a `Role` (contract `role-files`, section "Format"; `include` and `hide`…
│   │   ├── role.ts                  Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes…
│   │   └── runRole.ts               `runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract…
│   ├── t3/                          Adapter that answers the harness-bridge Engine contract on the t3 fork over its WebSocket RPC and HTTP wire.
│   │   ├── agentDefinition.ts       Decides whether the fork can honour an agent definition, translates it to the fork's body and PUTs it for a thread id.
│   │   ├── browser.ts               The stream of a t3 session's browser (`browser`, capability `browser`): the fork's preview stream WebSocket.
│   │   ├── checkpoints.ts           Lists, rewinds to, forks from and diffs checkpoints on the t3 fork; shares its rollback with turn removal.
│   │   ├── claudeToolHooks.ts       The Claude part of `beforeTool` on the t3 fork: how a claude-bare session's approval requests look and are answered.
│   │   ├── commands.ts              A t3 session's harness commands: listing them and running one (`commands`, `runCommand`, capability `commands`).
│   │   ├── contextBreakdown.ts      A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): finds what the breakdown…
│   │   ├── contextEdits.ts          Context folds and prunes on the t3 fork (capabilities `contextFold`, `contextPrune`): Pi's fold and prune records as…
│   │   ├── contextUsage.ts          Derives a session's context usage from the token usage the t3 fork records on its provider turns.
│   │   ├── dialogs.ts               Extension dialogs of a t3 session (`pendingDialogs`, `answerDialog`, capability `dialogs`) and the one mapping of the…
│   │   ├── engine.ts                The Engine implementation on the t3 fork: each operation as calls on one wire connection.
│   │   ├── errors.ts                Maps wire client failures to the contract's EngineError by the fork's error tag.
│   │   ├── events.ts                Live resumable event stream of the t3 adapter: per-session thread stream or all-sessions shell stream.
│   │   ├── index.ts                 Entry `harness-bridge/t3`: connects to a local t3 fork server and answers it as the contract's `Engine`. Provides…
│   │   ├── injectedContext.ts       Injecting context for a t3 session's agent (`injectContext`): declares `injectContext`, never `idleContext`.
│   │   ├── mapping.ts               Pure translation of fork records into contract shapes: session summaries, turn results and usage, harnesses, turn ids.
│   │   ├── modelSelection.ts        Changing a t3 session's model and thinking level (`setModel`, capability `modelSwitch`) on the fork's…
│   │   ├── nativeImport.ts          Imports a Pi session file as an idle pi-bare session on a copy in the fork's Pi session store, and resyncs it later.
│   │   ├── pendingMessages.ts       Pending messages on the t3 fork (`pendingMessages`): the steer and follow-up messages the harness has not read.
│   │   ├── piToolHooks.ts           The Pi part of `beforeTool` on the t3 fork: how a pi-bare session is gated and how its approval requests look.
│   │   ├── removeTurn.ts            Removing a turn on the t3 fork (`removeTurn`, capability `checkpoints`): a rollback to the checkpoint before it.
│   │   ├── runHooks.ts              Run hooks (onRunEnd, onUsage, beforeTool) on the t3 fork, run client-side per Engine connection from the thread stream.
│   │   ├── sessionDeletion.ts       Deleting a t3 session (`deleteSession`, capability `delete`): the fork's harness-neutral `thread.delete`.
│   │   ├── sessionListing.ts        Lists, searches, archives and pins sessions on the t3 fork, and looks up one session's summary.
│   │   ├── sessionSetup.ts          Replacing a t3 session's agent definition (`setAgent`); declares no capability: `setAgent` needs none.
│   │   ├── statusItems.ts           Status lines on the t3 fork (capability `statusItems`): Pi's extension status lines as `status` transcript items.
│   │   ├── threadRuns.ts            Follows one thread's runs over the fork's `orchestration.subscribeThread` stream until a condition holds. One…
│   │   ├── toolHookExtension.ts     Self-contained Pi extension that asks the adapter, by one input dialog per gated tool call, whether it may run.
│   │   ├── transcript.ts            Reads a t3 session's stored transcript over HTTP, maps fork turn items to contract items, appends current status lines.
│   │   ├── transcriptItems.ts       Pure mapping of one fork turn item to the contract's transcript items, for stored items and streamed ones.
│   │   ├── turnControl.ts           Turn control on the t3 fork: starting a turn with its delivery (`send`, `steer`, `queue`) and `interrupt`.
│   │   ├── usage.ts                 The subscription meters of the logins a t3 harness uses (`usage`, capability `usage`).
│   │   ├── wire.ts                  The t3 adapter's client for the fork's wire: one authenticated WebSocket speaking Effect RPC with JSON serialization,…
│   │   └── wireTypes.ts             Hand-declared encoded JSON shapes of the fork's payloads that the t3 adapter reads.
│   └── tools/                       Tool server kit: serves a consumer's tools as one MCP server over loopback HTTP to every thread of every harness
│       ├── index.ts                 Entry `harness-bridge/tools`: the tool server kit, built on the engine contract only (no t3 adapter import).
│       ├── listTools.ts             Lists the tools an HTTP MCP server offers, with the size of each tool's definition in characters.
│       ├── mcp.ts                   The MCP side of the tool server (contract `tool-server`, "/mcp"), on the official `@modelcontextprotocol/sdk`: one…
│       ├── sessionEvents.ts         Wake lines, UI-only parts, status lines and notices of sessions the engine does not wake (fixed-token clients), served…
│       ├── tokenStore.ts            The tool server's tokens (contract `tool-server`, "Tokens"): issued tokens (one per thread, bound to its session) and…
│       ├── toolServer.ts            Creates the tool server (contract `tool-server`): one loopback HTTP server that is the MCP server of every thread.
│       └── types.ts                 Types of the tool server kit (`harness-bridge/tools`): one MCP server over HTTP that serves a consumer's tools to every…
├── t3-fork.pin                      ?
└── tsconfig.json                    ?
```

## Entry points

- [`src/pi/index.ts`](map/src/pi/index.ts.md) — connectPi
- [`src/pi/service/main.ts`](map/src/pi/service/main.ts.md) — bun src/pi/service/main.ts '<ServiceLaunch JSON>'

## Pages

- [`.gitignore`](map/.gitignore.md)
- [`AGENTS.md`](map/AGENTS.md.md)
- [`README.md`](map/README.md.md)
- [`bun.lock`](map/bun.lock.md)
- [`docs/`](map/docs.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`package.json`](map/package.json.md)
- [`src/`](map/src.md)
- [`t3-fork.pin`](map/t3-fork.pin.md)
- [`tsconfig.json`](map/tsconfig.json.md)
