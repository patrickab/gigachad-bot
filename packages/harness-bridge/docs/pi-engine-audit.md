# Pi engine audit against Pi 1.11.0

What of `src/pi` could Pi itself do, and where the engine relies on Pi behaviour that its docs do not state. The questions and the measurements were answered before the wave changed any code. The verdict, the per-file table and the list of corrections name what the wave's merged commits did (listed with their subjects in "The wave's commits" at the end).

Path notation:

- Pi paths are relative to `packages/coding-agent/` of Pi at tag `v1.11.0` (`/home/noob/git/pi`), unless they start with `packages/`
- `SM` = `src/core/session-manager.ts`, `AS` = `src/core/agent-session.ts`
- Engine paths are relative to this repository
- Every Pi line cited here was re-read at `v1.11.0`; "by reading" marks behaviour not run

## Verdict

- No file of `src/pi` is replaced by a Pi feature. `SessionManager`, `RpcClient` and the SDK each break a constraint the engine has to keep
- The child-process model, the service, its event log and its writer lock stay
- No dependency on `@earendil-works/pi-coding-agent` is added, not even for types
- What the wave changed is small and has nothing to do with Pi features:
  - Two places where the engine misread Pi, corrected: live previews (`ae42605`), `handled` prompts (`0808b61`)
  - Gaps against Pi's rules, corrected: rewound tool set (`68eb087`), MCP names and Pi's tool binaries (`7e9b1ad`), `file://` paths (`8ed1608`), blank names (`1363d25`)
  - Cleanup: 24 lines saved net in `src/pi`, against about 35 estimated
    - 20 lines of dead guards in `engine.ts` (`585722d`, which adds 1 comment line in `service/sessionMethods.ts`)
    - 5 lines of duplicated helpers, moved into one new file `src/pi/files.ts` (`8c75f91`)
  - Also corrected: the thinking level reported after a model switch (`0e5f2b5`), Pi's upkeep entries counted as activity (`81616e3`), an idle process closed before Pi's cache warming ends (`1f8877c`), and the order of a turn's end, a defect found during the wave and not about Pi (`e1b0602`)
- `src/pi` held 47 files (17 in `src/pi`, 30 in `src/pi/service`), 8,750 lines before the wave, and holds 48 files (18 and 30), 8,996 lines after it: the corrections added 270 lines, the cleanup saved 24
- Every operation of the external API passes the adapter rule's first check, and all but `setAgent` pass the second. What Pi or t3 shaped sits mostly in field vocabularies and comments (see "The external API against the adapter rule"). The wave reworded the comments of findings X1, X2, X3, X8 and X10 (`cb597bd`); the others are follow-ups

## The four questions

### 1. `SessionManager` for reading, listing and forking: no

- **Reading** (`src/pi/sessionFile.ts`): `SessionManager.open` can write to the file it opens
  - A v1/v2 file is migrated and rewritten whole with `"w"` (SM:1114-1116, 1146-1157)
  - A file without a trailing newline gets one appended (SM:673). If a terminal Pi is appending at that moment, the two writes can interleave (inferred, not tested)
  - The engine's rule is that it never rewrites a session file and writes only under its writer lock
  - Cost of a whole-file load is about the same either way. One real 40 MB file under Bun: Pi's algorithm (copied, not Pi's code) took 149-184 ms, the engine's took 104-167 ms (scout run, 3 runs each)
- **Listing** (`src/pi/catalogue.ts`): `listAll` parses every line of every file on every call (`buildSessionInfo`, SM:804-894), with no index
  - Without a directory argument it reads only one level of subdirectories (SM:2002-2016), so it misses the 80 session files lying flat in the real sessions root. The catalogue reads recursively (`catalogue.ts:399`)
  - It gives no model, thinking level, last-turn state, parent session id or title rule, all of which the contract needs
  - `list`, `findById`, `continueRecent` and `forkFrom` create the default session directory (SM:599-603)
  - Measured for this audit: a generated throwaway tree of 400 files (206.8 MB) under Bun 1.4.5, 20 cores, page cache warm, two runs of the script

    | Call | Time |
    | --- | --- |
    | Pi 1.11.0 `SessionManager.listAll(dir)` (package from `gigachad-bot-prod/node_modules`) | 518-726 ms per call (6 calls) |
    | Engine catalogue, cold (no index) | 223-255 ms |
    | Engine catalogue, warm (same instance or reopened from its index) | 6-10 ms |

  - Scaled linearly by bytes to the real tree (2.3 GB, 4,135 files) that is about 6-8 s per Pi listing, against about 2.5-2.8 s cold and a stat per file warm. This is an estimate: generated lines are plain ASCII and the real mix of line sizes differs. The scout's earlier single-thread estimate of about 18 s did not count Pi's ten-file concurrency (SM:903)
  - Search has no Pi counterpart. `allMessagesText` would need the same full parse, covers all branches and has no item ids. The engine's search measured about 2.5 s over 4,135 real files for a query nothing holds (`src/pi/service/search.ts:10-12`)
- **Forking** (`src/pi/service/fork.ts`): neither Pi fork does what the engine needs
  - `forkFrom` takes a chosen id (SM:1890) but copies every entry of every branch, with no cut (SM:1907-1913)
  - `createBranchedSession(leafId)` cuts, but always picks a new id itself (SM:1720), re-chains entries around labels, and switches the manager onto the new file
  - The engine needs the id before the write, because the writer lock and the stored setup are keyed by it

### 2. `RpcClient` instead of `src/pi/piProcess.ts`: no

- It always spawns `node <cliPath>` (`src/modes/rpc/rpc-client.ts:81, 94-98`). The installed `pi` is a compiled binary, and the test rig's fake Pi runs under Bun
- Its environment is `{...process.env, ...options.env}` (`:96`): a variable cannot be removed
- `send` is private (`:556`), so it cannot write `extension_ui_response`. The engine needs that for dialogs and tool gates
- `stop()` signals the pid only, not the process group, and clears pending requests without rejecting them (`:145-167`). The engine spawns detached and kills the group so tool children die with Pi (`piProcess.ts:37, 133-140`)
- It offers no pid and no exit callback, which `service/lifecycle.ts` needs to record and kill leftover Pi processes
- Lines saved: about 45 lines of request correlation would go, but adapters for the above would add them back. Net 0

### 3. The SDK in process instead of `pi --mode rpc` children: no

| Concern | Child process (today) | SDK in the service process |
| --- | --- | --- |
| Crash isolation | A crashing Pi ends one session's turn (`TURN_LEFT_WITHOUT_END`) and the next send starts a new process | Extensions run inside the host process (`docs/security.md:90`). A stray rejection, `process.exit` or a blocking sync call of any session's extension takes down every session and the service |
| Runs surviving a consumer restart | The service keeps Pi running; consumers reconnect and resume the event stream from a cursor | No daemon, attach or resume in Pi. `subscribe` is an in-memory listener array (AS:1508-1518). The service would still be needed |
| Per-session extensions | One process per session, each with its own `--agent-dir` and `--extension` flags | The agent dir is process-global: `getAgentDir()` reads `process.env.PI_CODING_AGENT_DIR` on every call (`src/config.ts:637-643`), and `--agent-dir` is implemented by setting it (`src/cli/agent-dir-arg.ts:20-23`). The extension cache is module-global and keyed by one cwd (`src/core/extensions/loader.ts:144-166`) |
| Per-session environment | Each child gets its own environment from the launch | The bash tool runs with the host's `process.env` plus the global agent dir's `bin` (`src/utils/shell.ts:244-256`) |

- Pi's own docs place isolated or long-lived integrations on RPC (`docs/rpc.md:3-10`; `docs/sdk.md:3-5`)
- The SDK would also make the engine run the npm package instead of the installed `pi` binary terminals run (see the last section)
- What it would save: `piProcess.ts` and parts of `launch.ts`, `agentDir.ts` and `liveSession.ts`. The scout guessed 200-300 lines net. That is a guess, since dialogs and event translation would be rewritten

### 4. Service, event log and locks: all three stay

- **Service**: needed for runs that outlive a consumer and for one owner of each Pi process. The SDK offers neither (question 3)
- **Event log** (`src/pi/service/eventLog.ts`): Pi has no cursor-resumable stream
  - `subscribe` has no cursor or replay (AS:1508-1518)
  - RPC `get_entries{since}` reads persisted entries only (`src/modes/rpc/rpc-mode.ts:645-656`)
  - Several events leave no trace in the session file: streaming item previews, pending-list changes, dialogs, notices, context usage, a crashed turn's end
- **Writer lock** (`src/pi/service/writerLock.ts`): Pi locks no session file
  - `SessionManager` creates with `wx` (SM:1208) and appends with plain `appendFileSync` (SM:1218)
  - Pi uses `proper-lockfile` only for `auth.json`, `settings.json`, `trust.json`, MCP OAuth and package updates
  - The lock also orders the engine's own non-Pi writes: fork, delete, setup, injection
- **Open-elsewhere check** (`src/pi/service/outsideWriters.ts`): stays an estimate from `/proc`, since a terminal Pi leaves no trace of an open session. An exact lock is possible only through an extension in the user's agent dir (open for the owner, below)

## Per file

Verdicts: keep | replace by a named Pi feature | simplify | remove. "Lines" is the count before the wave, then after it where the wave changed the file. "Lines saved" counts the lines the wave's cleanup commits (`585722d`, `8c75f91`) removed net from the file; a negative number is lines the cleanup moved into it. "This wave" names each defect corrected and its commit; the lines a correction added are not counted as saved.

| File | Lines | Verdict | Rests on | Lines saved | This wave |
| --- | --- | --- | --- | --- | --- |
| `src/pi/agentDir.ts` | 110 → 119 | keep | Pi has no settings or MCP-config flag; the agent dir is its only isolation (`src/config.ts:637-643`) | 0 | links the user's `bin`, so `fd` / `rg` are not downloaded again at every start (`7e9b1ad`) |
| `src/pi/catalogue.ts` | 609 → 628 | keep | `listAll` full parse (SM:804-894), subdirectories only (SM:2002-2016); measured above | 8 | blank `session_info` name read as cleared (SM:836-838) and comment at `:14-15` corrected (`1363d25`); a turn-handled record ends its turn (`0808b61`); `updatedAt` ignores Pi's `usage` entries, index version 4 (`81616e3`) |
| `src/pi/client.ts` | 437 | keep | no daemon or resume in Pi (AS:1508-1518) | 0 | — |
| `src/pi/contextEdits.ts` | 319 → 318 | keep | reads pi-context-prune records, which Pi does not interpret | 1 | characters-per-token rule taken from `src/contextBreakdown.ts` (`8c75f91`) |
| `src/pi/definition.ts` | 225 → 236 | keep | MCP name rule `packages/mcp/src/config.ts:51, 63`; `-`/`_` clash `src/extensions/mcp/config.ts:120-122` | 0 | MCP server names checked by Pi's rule (`7e9b1ad`) |
| `src/pi/engine.ts` | 342 → 322 | simplify | `setAgent` is a built-in group (`service/sessionMethods.ts:65`), so `SERVED_METHODS` / `notBuilt` (lines 86, 260 and 283-285 before the wave) never fired | 20 (estimate was ≈25) | dead guards removed: `SERVED_METHODS`, `notBuilt` and the capability checks before each call, since every group is built (`585722d`) |
| `src/pi/files.ts` | new: 56 | keep | engine file helpers | −56 | the one home of `NEWLINE`, write-by-rename and read-unless-missing (`8c75f91`) |
| `src/pi/ids.ts` | 89 | keep | Pi has no item ids independent of entry ids | 0 | — |
| `src/pi/index.ts` | 54 → 49 | simplify | `isInside` duplicates `catalogue.ts:365` | 5 (estimate was ≈4) | `isInside` taken from `service/paths.ts` (`8c75f91`) |
| `src/pi/launch.ts` | 147 → 148 | keep | every flag documented in `docs/cli.md` (combinations below) | −1 | `definedValues` exported for `service/models.ts` (`8c75f91`) |
| `src/pi/marks.ts` | 78 → 69 | keep | Pi has only per-entry labels | 9 | file helpers from `files.ts` (`8c75f91`) |
| `src/pi/piExtension.ts` | 109 → 137 | keep | no RPC command moves the leaf in place or appends a custom message (`src/modes/rpc/rpc-types.ts:20-74`) | 0 | command `/harness-bridge-turn-handled <key>` appending the turn-handled record, a `custom` entry `harness-bridge.turn-handled` with `data: { turn: <key> }` (`0808b61`); the active tools kept across a rewind, Pi's `system` loadout message ignored (`68eb087`) |
| `src/pi/piProcess.ts` | 141 → 159 | keep | `RpcClient` (question 2) | 0 | last stdout lines read before exit ends the turn (`0808b61`) |
| `src/pi/runHooks.ts` | 461 | keep | Pi has no approval channel to a remote decider | 0 | — |
| `src/pi/sessionFile.ts` | 146 | keep | `open` can write (SM:673, 1114-1116) | 0 | — |
| `src/pi/structuredOutput.ts` | 124 | keep | JSON mode is no constraint on the response (`docs/cli-integration.md:42`) | 0 | — |
| `src/pi/toolHookExtension.ts` | 86 | keep | Pi does not ask before tool calls (`docs/security.md:3`); `tool_call` `{block}` is the documented gate (`docs/extensions.md:987`) | 0 | — |
| `src/pi/transcriptItems.ts` | 479 → 493 | keep | Pi has no turn or item model. About 12 lines restate `calculateContextTokens`, which only a runtime import would replace | 0 | a turn-handled record reads as a completed turn with zero usage (`0808b61`) |
| `service/checkpoints.ts` | 246 | keep | `branch()` moves the leaf in memory only (SM:1629-1634); the leaf on load is the last line (SM:1124-1134) | 0 | — |
| `service/commands.ts` | 72 | keep | thin over `get_commands` | 0 | — |
| `service/contextEdits.ts` | 13 | keep | declares a capability only | 0 | — |
| `service/contextUsage.ts` | 115 | keep | `get_session_stats.contextUsage` is an estimate over the projected context (AS:4546), a different measure | 0 | — |
| `service/dialogs.ts` | 276 | keep | documented protocol (`docs/rpc-extension-ui.md`) | 0 | — |
| `service/eventLog.ts` | 225 | keep | question 4 | 0 | file helpers from `files.ts`, 10 lines out and 10 in (`8c75f91`) |
| `service/fork.ts` | 107 | keep | `forkFrom` no cut (SM:1907-1913); `createBranchedSession` no chosen id (SM:1720) | 0 | — |
| `service/images.ts` | 30 | keep | engine image ids | 0 | — |
| `service/injectedContext.ts` | 297 | keep | no RPC command adds a custom message (`rpc-types.ts:20-74`); `pi.sendMessage` is the route (AS:2580) | 0 | — |
| `service/lifecycle.ts` | 214 → 219 | keep | crash recovery and idle close are the service's own | 5 | file helpers from `files.ts` (`8c75f91`); idle close after 30 minutes instead of 10, the close itself shared with `setAgent.ts` (`1f8877c`) |
| `service/liveSession.ts` | 493 → 587 | keep | `message_update` carries no message (`src/modes/json-event.ts:10-18`; `docs/json.md:72`); `handled` starts no run (`docs/rpc.md:67`) | 1 | previews rebuilt from `message_start` and the deltas (`ae42605`); a `handled` answer ends its turn and appends the turn-handled record (`0808b61`) |
| `service/main.ts` | 27 | keep | service entry | 0 | — |
| `service/marks.ts` | 36 | keep | as `marks.ts` | 0 | — |
| `service/models.ts` | 87 → 83 | simplify | `get_available_thinking_levels` answers for the current model only (AS:2936-2939); `definedEnvironment` duplicates `launch.ts:144` | 4 (estimate was ≈4) | `definedEnvironment` replaced by `launch.ts`'s `definedValues` (`8c75f91`) |
| `service/modelSwitch.ts` | 121 → 124 | keep | `set_model` / `set_thinking_level` over RPC | 0 | a passed level is always set after `set_model`, a model alone takes the level Pi gives it (`0e5f2b5`) |
| `service/outsideWriters.ts` | 158 | keep | Pi leaves no trace of an open session | 0 | — |
| `service/paths.ts` | 47 → 56 | keep | engine paths | −9 | the one home of `isInside` (`8c75f91`) |
| `service/protocol.ts` | 123 | keep | engine wire format | 0 | — |
| `service/runUsage.ts` | 186 | keep | no per-turn usage sum in RPC; `message_update.usage` is per message | 0 | — |
| `service/search.ts` | 148 → 136 | keep | no Pi search; measured above | 12 | file helpers from `files.ts` (`8c75f91`) |
| `service/server.ts` | 296 | keep | the service's socket | 0 | — |
| `service/sessionDeletion.ts` | 43 | keep | Pi has no library delete | 0 | — |
| `service/sessionMethods.ts` | 155 → 156 | keep | engine registry | −1 | header comment: a group may name no method (`585722d`) |
| `service/sessions.ts` | 554 → 581 | keep | engine session state; writes the header eagerly, which Pi loads (SM:1053-1075) | 7 | file helpers from `files.ts` (`8c75f91`); a turn's result resolves only after the session's closing `session.updated` is logged, and a failed look for outside entries no longer holds the turn's end and its writer lock (`e1b0602`) |
| `service/setAgent.ts` | 34 → 40 | keep | engine setup store | 0 | closes the session's idle Pi process (`1f8877c`) |
| `service/structuredOutput.ts` | 10 | keep | declares a capability only | 0 | — |
| `service/toolHooks.ts` | 239 → 244 | keep | Pi expands `file://` paths (`src/utils/paths.ts:128-130`, through `resolvePath` `:135-139`) | 8 | `writes` names the file Pi writes: `~`, `~/` and `file://` expanded as Pi does, `@` kept, a malformed URL `unknown` (`8ed1608`); file helpers from `files.ts` (`8c75f91`) |
| `service/turnControl.ts` | 276 → 278 | keep | steer via `prompt` + `streamingBehavior`; `clear_queue` before `abort` (`docs/rpc-commands.md:128`) | 0 | a cancelled turn's waiters hear of its end after the session's announcement (`e1b0602`) |
| `service/usageMeters.ts` | 31 | keep | the operation must answer | 0 | — |
| `service/writerLock.ts` | 135 → 124 | keep | no session lock in Pi (SM:1208, 1218) | 11 | file helpers from `files.ts` (`8c75f91`) |

`service/` = `src/pi/service/`. The audit also found duplicated helpers inside `src/pi` beyond the simplify rows: `NEWLINE = 0x0a` in three files and the write-beside-then-rename pattern in seven. `8c75f91` moved both into `src/pi/files.ts`, with a read that answers `undefined` for a missing file; no copy is left in `src/pi`. Left separate on purpose: the catalogue's index load (`catalogue.ts`), which also treats `ENOTDIR` as missing. Measured: `src/pi` counted 8,931 lines before `8c75f91` and 8,926 after it, `files.ts` included.

Total: 0 lines replaced by Pi features; 24 lines saved net by the cleanup (`585722d`: 20 out of `engine.ts`, 1 comment line into `service/sessionMethods.ts`; `8c75f91`: 5), against about 35 estimated. Outside `src/pi`, `8c75f91` moved the characters-per-token rule into `src/contextBreakdown.ts` (1 line more there).

## Where the engine relies on undocumented or contradicted Pi behaviour

### Contradicted by Pi's docs or source, corrected in this wave

Line numbers of engine files in this section are those before the wave.

- **Live previews** (`service/liveSession.ts:318-319, 369-378`) read `message_update.message`
  - Pi removes it on the wire (`src/modes/json-event.ts:10-18`, `docs/json.md:72`), so real Pi produces no previews
  - The fake Pi sends it "as Pi's do" (`test/support/fakePi.ts:76, 1026`), which hides the gap
  - Corrected (`ae42605`): the streaming message is rebuilt from its `message_start` message and each delta; the fake Pi's `message_update` carries `usage` only, as Pi's wire does
- **A `handled` prompt** (`service/liveSession.ts:269`): the turn waits for `agent_settled`, which never comes for a prompt answered `handled` (`docs/rpc.md:67`)
  - Corrected (`0808b61`): the turn ends there, and the service has Pi append a `custom` entry `harness-bridge.turn-handled` with `data: { turn: <key> }` (the turn's key, as in the turn marker) through the command `/harness-bridge-turn-handled` of `src/pi/piExtension.ts`
  - This adds a fifth kind of entry the engine writes into session files, beside the turn marker `harness-bridge.turn`, the steer mark `harness-bridge.steer`, the injected context `harness-bridge.injected-context` and the rewind record `harness-bridge.rewind`
  - The catalogue and the stored transcript read a turn with that record as completed with zero usage, so the session reads `idle` instead of `failed` after every extension command run as a turn. A turn marker alone still reads as a turn without an end
- **Process exit** (`src/pi/piProcess.ts:53`): the turn ends on `exit`, which can fire before stdout is drained, so a final `agent_settled` line could be lost. Inferred, not reproduced. Corrected (`0808b61`): the last lines are read before the exit ends the turn; a test covers a process that exits at once
- **Tool set after a rewind**: `navigateTree` ends with `_restoreToolsFromTranscript()` (AS:4408), which re-activates the tool loadout recorded on the target branch (AS:1987-2025)
  - The loadout is documented (`docs/session-format.md:80`); its restore on navigation is not
  - Under `--no-builtin-tools --tools +a,+b` the built-in tools stay registered: no allowlist is set for a `+` list (`src/core/sdk.ts:278-282`)
  - So a rewind past a `setAgent` re-enables a tool the current setup removed, and drops a built-in tool it added (by reading)
  - Corrected (`68eb087`): the extension's rewind command reads the active tools before the move and sets them again after it, so after a rewind the session's active tools are those of its current setup, both ways: a built-in tool the setup removed stays off, one it added stays on. At process start nothing needed fixing (next bullet)
  - Covered by a test on the fake Pi (`test/pi/rewind.test.ts`): a built-in tool the setup removed stays inactive after a rewind and after a fresh process start. Not covered: extension tools, a tool whose definition changed, and Pi's `switch_session` restoring tools
- **Tool set at process start**: the launch's tools win. The restore at AS:585 runs only when `usesDefaultTools`, which is false whenever `--no-builtin-tools` or `--no-tools` is given (`src/core/sdk.ts:459`)
- **MCP server names**: Pi requires `[A-Za-z0-9_-]+` (`packages/mcp/src/config.ts:51, 63`) and rejects names differing only in `-`/`_` (`src/extensions/mcp/config.ts:120-122`). Such a server was silently dropped. Corrected (`7e9b1ad`): a setup breaking either rule rejects `invalid_input`
- **`bin` in the session agent dir**: `find` and `grep` download `fd`/`rg` into the agent dir's `bin` when they are not on PATH (`src/core/tools/find.ts:191`). The session agent dir is rebuilt at every start (`src/pi/agentDir.ts:35-37`). Corrected (`7e9b1ad`): the session agent dir links the user's `bin` when it exists
- **`writes` of `file://` paths** (`service/toolHooks.ts:231-233`): Pi turns `file:///x` into `/x` (`src/utils/paths.ts:128-130`), while the engine reports `<workspace>/file:/x`. The comment's "`@` stripped" does not hold for 1.11's tools
  - Corrected (`8ed1608`), beyond the planned `unknown`: `writes` names the file Pi writes, with `~`, `~/` and `file://` expanded as Pi does and `@` kept; only a malformed `file://` URL answers `unknown`
- **Blank session name** (`catalogue.ts:296`): Pi reads a blank `session_info` name as cleared (SM:836-838, 1372-1375), the engine as title `""`. Corrected (`1363d25`): a blank name counts as none, so the title falls back to the first message
- **Unlinked files** (`catalogue.ts:14-15`) claims Pi chains a file without `parentId`s in file order. That holds only for v1 migration (`migrateV1ToV2`, SM:287); a v3 load follows `parentId` (SM:1519-1530). Corrected (`1363d25`): the comment names the file-order chain as the catalogue's own fallback
- **`set_model` and the thinking level**: `set_model` does not reset the level. The full rule (AS:2948-2960, then clamped to the levels the new model has at AS:2891-2893):
  - the target model's per-model level from settings, else
  - the settings' `defaultThinkingLevel`, else
  - the current level
  - Pi writes a `thinking_level_change` entry only when the level changes
  - The engine sent `set_thinking_level` only when the asked level differed from the one before the switch (`service/modelSwitch.ts:82-83`), so a switch through a live Pi could end on the settings' level while the engine reported the old one
  - Corrected (`0e5f2b5`): after a model switch through a running Pi process the engine reports the level Pi runs with. A passed level is always set after `set_model`; a model alone takes the level Pi gives it, which Pi records
  - Unchanged: without a running Pi process a model alone keeps the recorded level, since no `set_model` runs and Pi's rule is not applied; the next Pi process takes the level from the file
  - Not checked: what the fake Pi does at start with a settings `defaultThinkingLevel`
- **Also corrected in this wave**:
  - The catalogue's `updatedAt` no longer counts Pi's `usage` entries, which the cache warmer appends to idle sessions and which never enter the conversation (`81616e3`)
    - Every other entry type still counts as activity, the engine's turn marker and `harness-bridge.turn-handled` included
    - Owner-visible: the catalogue's index version moved from 2 to 3 (`1363d25`) and then to 4 (`81616e3`), so an existing state dir re-reads all its session files once after the update, a cold listing (about 2.5-2.8 s on the real tree, estimated in question 1)
  - An idle Pi process closes after 30 minutes instead of 10 (`service/lifecycle.ts`), matching Pi's `CACHE_WARMING_MAX_IDLE_AGE_MS` (`packages/ai/src/cache-warming.ts:34`): Pi warms an idle session's prompt cache only in its living process. A `setAgent` on an idle session closes its process at once, so the next turn starts with the new setup (`1f8877c`)
    - Limit: a `setAgent` that arrives in the short moment between a send being recorded and that turn taking the writer lock finds a running turn and closes nothing, so that one turn can still run on the old setup. A caller that waits for `setAgent` to resolve before it sends never meets it
    - A `setAgent` during a running turn closes nothing either: that process keeps the old setup until it closes (finding X7)
  - The tool server wakes a session through `injectContext` with a required reaction where its harness declares the capability (`pi-bare` on the Pi engine, the bare harnesses on the t3 adapter), and through a steer elsewhere (`6f3f812`, `src/tools/toolServer.ts`)
    - Owner-visible: such a wake shows as one `context_injected` item (`summary` the line, `outcome` `"info"`, `source` the tool server, `react` true), no longer as a `user` item and a pending steer
    - A user's stop keeps the wake in the conversation instead of dropping it
    - Each wake reads `getSession` and `harnesses()` before it delivers: two engine calls more
  - Not a Pi matter, not in the audit's first list: the order of a turn's end (`e1b0602`)
    - Before, a turn's result could resolve before the session's idle `session.updated` was announced, so the conformance test "events > a session stream yields the turn's start…" failed intermittently on the Pi rig (expected status running, received idle)
    - Now on every path (settled, failed, refused, cancelled, process exit) a turn's waiters (`awaitTurn`, a send's result) hear of its end only after that announcement
    - A turn that failed or was cancelled before it reached Pi now also gets an idle `session.updated`, one more event of the existing shape; before, it got none
    - A failed look for entries of another writer is logged instead of holding the turn's end and its writer lock
    - Nothing a consumer calls or receives changed shape; the conformance suites are unchanged
    - Rule for later work in `src/pi`: nothing may wait on a turn's result inside a live session's event order (`inEventOrder` or a Pi event observer), since the turn's end and its announcement run there and would deadlock
- **Contracts `pi-facts`, `pi-session-tree` and `pi-fake-native`** were not rewritten in this wave (follow-up). Their corrections:
  - `message_update` carries no message (above)
  - The full `set_model` thinking-level rule (above): `pi-facts` and `pi-fake-native` still state "a model alone keeps the thinking level"
  - The `harness-bridge.turn-handled` entry (above)

### Relied on, documented only by source (correct for 1.11.0, a Pi upgrade can change it)

- The leaf on load is the file's last entry line (SM:1124-1134). Checkpoints and the catalogue depend on it
- `navigateTree` puts the leaf on the parent of a user or `custom_message` target, on the target otherwise (AS:402-410)
- An extension command sent as a prompt runs before the prompt is answered `handled` (AS:2264-2272)
- `--no-builtin-tools --tools +a,+b` as a combination (`src/core/sdk.ts:273-282`). Each flag is documented, the pair is not (`docs/cli.md:123-136`)
- `--append-system-prompt ""` keeps `APPEND_SYSTEM.md` out; a system prompt file holding `" "` avoids Pi's default prompt
- `models-store.json` is read from the agent dir; no doc names it
- `entry_appended` fires for usage and context-edit entries too, while `docs/json.md:122` names only `pi.appendEntry()`
- `get_available_models` carries `thinkingLevelMap`, which `docs/rpc-commands.md` does not list

## The external API against the adapter rule

The rule (`README.md`, "Principle: a versatile adapter"): the contract says what an operation means and guarantees, each adapter decides how. Harness types, names, ids, file formats and process details stay inside the adapter. Two checks apply to each operation:

- **C1**: could an adapter for another harness implement it, or decline it through a capability, without imitating the first?
- **C2**: does its description still make sense with every harness name removed?

Scope:

- The main entry (`src/index.ts`), `src/contract.ts`, the conformance suites (`src/conformance/`) and what `connectPi` returns (`src/pi/index.ts`)
- Accepted exception, not judged: `PiExtras` with its path validators (including their use in `src/places/layerFile.ts:503-507`), `piAgentDir` and the suites' `readsPiExtras`
- The roles and places modules of the main entry name no harness beyond that exception

### Operations

Every operation of `Engine` passes C1, and all but `setAgent` pass C2. Operations a harness may lack are gated by a capability with a neutral name.

| Operation | C1 | C2 | Note |
| --- | --- | --- | --- |
| `capabilities`, `harnesses`, `close` | yes | yes | — |
| `usage` | yes | yes | capability `usage`; Pi answers `[]` |
| `createSession`, `getSession`, `list`, `search`, `archive`, `pin` | yes | yes | finding X9 on `alsoTools` |
| `attachHooks` | yes | yes | — |
| `importNative`, `resyncNative` | yes | yes | "native session file" assumes a file, and a harness without one declines. Pi declines both. Finding X8 |
| `send`, `interrupt`, `awaitTurn`, `pendingMessages` | yes | yes | `steer` / `queue` gated by capabilities |
| `events`, `transcript`, `image` | yes | yes | findings X5, X6 on item contents |
| `contextUsage`, `contextBreakdown` | yes | yes | finding X4 on row names |
| `checkpoints`, `rewind`, `removeTurn`, `fork`, `diff` | yes | yes | `fileRestore`, `fork`, `diffs` gated |
| `browser`, `answerSecret` | yes | yes | capabilities `browser`, `secrets` |
| `setModel` | yes | yes | — |
| `commands`, `runCommand` | yes | yes | finding X3 on `source` |
| `pendingDialogs`, `answerDialog` | yes | yes | finding X2 |
| `deleteSession` | yes | yes | — |
| `setAgent` | yes | partly | finding X7: its guarantee speaks of harness processes |
| `injectContext` | yes | yes | nothing in its input, result, errors or guarantees needs Pi; `idleContext` gates `react: false` |

`connectPi` takes Pi's agent dir, a state dir and the command that runs Pi. These are construction options of a Pi adapter, which the rule allows. What it returns is a plain `Engine`.

### Findings

| Id | Where | Shaped by | Verdict | Harness-neutral replacement | Consumer notices | When |
| --- | --- | --- | --- | --- | --- | --- |
| X1 | `src/contract.ts:153-154`: `open_elsewhere` explained as "a terminal Pi holds its file" | Pi | reword | "the session has a writer outside the engine" (the comment's first half) | no | done (`cb597bd`) |
| X2 | `src/contract.ts:427`: "Pi's editor dialog is `input` with `multiline`" | Pi | reword | "`multiline`: the answer may span lines" | no | done (`cb597bd`) |
| X3 | `src/contract.ts:415`: `HarnessCommand.source` values `extension` / `skill` / `prompt` are Pi's `get_commands` sources, undefined in the contract | Pi | keep the values, define them | one line per value: built into the harness, added by a plugin or extension, from a skill, from a prompt template | no (doc only); renaming would break `gigachad-bot` `ThreadView.tsx:143` | done (`cb597bd`) |
| X4 | `src/contract.ts:329-330`: built-in tool rows the harness reports "carry the harness's own names" | t3 | follow-up | name a row by its `BuiltinTool` id where one matches, the harness name otherwise | yes: `gigachad-bot` shows the row names (`src/frontend/features/pi/contextUsage.ts:61-62`) | follow-up; needs `src/t3` |
| X5 | `src/contract.ts:382`: `native` item `{ harness, kind, data }` hands a harness's raw item to consumers | t3 (`src/t3/transcriptItems.ts:184`) | follow-up | the adapter maps such items to `notice` / `status` or drops them; the variant goes | yes: `gigachad-bot` declares the variant (`src/frontend/lib/domain/threads.ts:128`), shows a harness error item's message (`src/frontend/lib/client/state/transcript.ts:92, 337-338`) and tests it (`state/__tests__/transcript.test.ts:54-62`) | follow-up; needs `src/t3` and `gigachad-bot` |
| X6 | `src/contract.ts:379, 457-459`: `tool_call.name` / `input` and `ToolCallRequest.name` / `input` are the harness's own tool names and input shapes; `input` is only "as complete as the harness's approval path passes it" | Pi and t3 | follow-up | an added optional neutral field naming the tool (`BuiltinTool` id, or server and tool for MCP); `writes` is already neutral | an addition: no. Replacing `name`: yes, `agent-factory` puts it into refusal texts (`src/task/thread-task.ts:227`) | follow-up; needs `src/t3` |
| X7 | `src/contract.ts:627-628`: `setAgent` guarantees "every harness process started after it resolves" | Pi (one process per session) | follow-up | "every turn that starts after it resolves uses the new definition; a running turn ends with the old one" | no consumer calls `setAgent` | follow-up. Since `1f8877c` the neutral guarantee holds on Pi for an idle session. Still open: after a `setAgent` during a running turn, the process keeps the old setup until it closes, so turns after the running one may still use it; Pi meets the guarantee once such a process also closes at its turn's end |
| X8 | `src/contract.ts:550-553`: `importNative` names no capability, though Pi declines it with `importSessions` (`src/pi/engine.ts:107-109`) | — | complete the doc | "Capability `importSessions`", as `resyncNative` names its capability | no | done (`cb597bd`) |
| X9 | `src/contract.ts:503-504`: `alsoTools` takes tool names without saying whose: in practice the harness's own | Pi and t3 | follow-up | `BuiltinTool` ids and MCP server/tool names, mapped by the adapter | no consumer passes `alsoTools` | follow-up; needs `src/t3` |
| X10 | `src/contract.ts:2`: "written as plan t3-engine's engine-contract states them" | t3 | reword | drop the plan name | no | done (`cb597bd`) |

Kept on purpose, though their vocabulary comes from Pi:

- `BuiltinTool` (`read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, …) and `ThinkingLevel`: generic words, and a harness lacking one rejects `unsupported` with field `tools`, or omits the level from `Model.thinkingLevels`
- The exact context-file block `<project_instructions path=…>` (`src/contract.ts:210-212`): Pi renders the same block, but any adapter can produce the text, and role files rely on it
- `harnessSessionId` (`src/contract.ts:238-242`) names Pi and Claude only as examples; the description holds without them
- `context_folded` with `ledger` and `children` comes from the pi-context-prune extension; the fields are optional and gated by `contextFold`

Conformance suites: they use only the `Engine` contract. Harness specifics sit in the subject an adapter supplies (`toolNames`, `nativeSession`, `closeIdleProcess`, `toolHookLimits`), not in what a consumer sees. One gap there: `toolHookLimits` (`src/conformance/subject.ts:192`) lets a harness gate less than every call whole, and a consumer cannot learn that limit. It belongs with X6 as a follow-up.

## Open for the owner, not carried out

- **Exact open-elsewhere lock**: an extension in the user's agent dir writing a lock on `session_start` / `session_shutdown` (`docs/extensions.md:473, 601`)
  - Today the engine writes nothing into the user's agent dir
  - It would still need a pid check: a crash or SIGKILL skips `session_shutdown`
  - It would not cover terminals started with `--no-extensions`
- **`extras.idleCommand`**: validated (`src/pi/definition.ts:155, 175-180` after the wave) but never used by the Pi engine, and not rejected `unsupported` either. Still so after the wave; listed in the README's limits
- **Model lister**: it loads the user's extensions (`service/models.ts:54`, no `--no-extensions`), while a session with a setup does not. A listed model can then fail at that session's start. Still so after the wave; listed in the README's limits
- **`events()` without a cursor**: subscribes at the call, and the subscription stays open on the service until it is iterated and ended (`src/pi/client.ts:12-13, 87-88`)
- **Helpers duplicated between `src/pi` and `src/t3`**: about 55 lines each in run hooks and in definition checks. `src/t3` is not touched in this wave
- **The "unfilled group" test** of `test/pi/operationGroups.test.ts` stays, though every group is built and `585722d` removed the engine's guards it covered: it now checks no operation. Its branch `setAgent.methods.length === 0` stays with it. Removing an existing test needs the owner's approval
- **Consumers of wake lines, not checked**: code in `gigachad-bot` or `agent-factory` that renders or counts wake lines as `user` items sees none on a harness with `injectContext` since `6f3f812`
- **Follow-ups the wave left**: findings X4, X5, X6, X7, X9 and the `toolHookLimits` gap (above); the three Pi contracts named at the end of the corrections

## Staying in step with the installed `pi`, and why no dependency is added

- The engine runs the installed `pi` program (1.11.0 here, `pi --version`) through RPC. Its only coupling to Pi's version is the session format and the RPC wire
- A package dependency would track a different thing:
  - `VERSION` is the loaded package's own `package.json` version (`src/config.ts:607`)
  - `CURRENT_SESSION_VERSION` is the package's constant
  - RPC carries no version field
- Keeping both in step would take two measures:
  - An exact pin equal to the installed program's version
  - A start-up check comparing the package's `VERSION` with `pi --version` (about 0.5 s per check, scout measurement)
- No dependency is added:
  - **Whole index only**: the package exports only `.` and `./rpc-entry` (`package.json:14-22`). Its index pulls in `main`, the TUI and `undici`. Import measured at 537-843 ms under Bun in this audit's runs
  - **Consumers pin differing versions**: consumers compile harness-bridge from source and pin their own Pi versions. `agent-factory` pins 1.10.0 (`agent-factory/package.json:23`) while `pi` is 1.11.0. Even a type-only import would then check the engine against whatever version each consumer resolved
  - **Little to gain**: a type import would save about 110 lines of hand-declared shapes (`src/pi/sessionFile.ts:11-95` and about 27 lines in the service)
  - **Contract**: consumers never import engine types (`AGENTS.md`)
- A newer package opening an older-format file would rewrite it (SM:1114-1116). The engine never opens a file through Pi's library, so this risk does not arise today

## The wave's commits

The merged commits after this audit (`b9dfdb3`), with their changed lines under `src/` (added / removed):

| Commit | Subject | `src/` lines |
| --- | --- | --- |
| `6f3f812` | fix(tools): a wake survives a stop by reaching the agent as injected context | +68 / −21 |
| `1363d25` | fix(pi): a cleared session name falls back to the first message as title | +8 / −4 |
| `8ed1608` | fix(pi): a gated write to a file:// path reports the file Pi writes | +18 / −5 |
| `cb597bd` | docs(contract): the contract's comments describe operations without naming a harness | +8 / −3 |
| `7e9b1ad` | fix(pi): MCP server names follow Pi's rule and the session agent dir keeps Pi's tool binaries | +44 / −24 |
| `585722d` | refactor(pi): the engine drops guards of operation groups that are all built | +45 / −64 |
| `ae42605` | fix(pi): live previews are built from Pi's delta-only message_update | +73 / −10 |
| `0808b61` | fix(pi): a prompt Pi handles without a run ends its turn, and a process's last lines are read before its exit | +116 / −25 |
| `68eb087` | fix(pi): a session's active tools are those of its current setup after a process start and a rewind | +11 / −2 |
| `8c75f91` | refactor(pi): one home for the helpers src/pi declares several times | +118 / −122 |
| `81616e3` | fix(pi): Pi's upkeep entries do not count as session activity | +21 / −6 |
| `1f8877c` | fix(pi): an idle Pi process lives through Pi's cache warming and closes when its setup changes | +32 / −16 |
| `0e5f2b5` | fix(pi): the thinking level reported after a model switch is the one Pi runs with | +9 / −6 |
| `e1b0602` | fix(pi): a turn's waiters hear of its end only after the session's idle summary is announced | +62 / −26 |
