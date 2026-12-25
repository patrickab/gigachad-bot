# `genai-host/src/tools/process.ts`

The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends.

An agent starts servers, builds or watchers here, and the user can attach to the same tmux window. The file has two halves. The tool and its watcher run in genai-host; a small runner, this same file started inside each tmux window, runs the command, masks secrets in its output and records the exit code. The runner outlives genai-host where tmux got a systemd scope of its own, so processes survive a restart there; the watcher then loads the runs from disk once and reports each exit to the agent. When a thread is deleted, its processes and files are removed.

Consumes:
- tmux, mkfifo, bash and ps, and systemd-run where available
- Secrets resolved by name or handle for the calling role
- Whether the calling session only reads its workspace
- The engine's context injection, with the wake line as a fallback where the engine cannot inject or a terminal Pi holds the session

Provides:
- Start, logs, send, keys, stop and list for the calling session's processes
- Reports of an exit or of output matching a pattern, without the output itself
- A notice to the user for a failed or lost process, none for success or a stop
- The number of running processes as the thread's status line
- The end of a deleted thread's processes, files and reports; it rejects when a process survives SIGKILL, with the files removed all the same
- The state directory setting shared by the tool host and the browser sessions
- Where a session's running processes can be attached to (tmux socket and session), nothing when none runs; the backend asks genai-host instead of knowing the naming

Invariants:
- Secret values reach the runner only over a one-shot, owner-only socket, never through arguments, files or tmux's environment
- Output is masked before it reaches the log on disk
- A session that only reads its workspace may not start, send or press keys: tmux runs outside its read-only mount, so a process could change the checkout
- A process is finished only when its exit file exists; quiet output means nothing
- Each exit is reported at most once: the reported mark is written before the report, so a report that fails is logged and not repeated
- After its first pass, which visits every run on disk, the watcher reads only runs whose exit is not both recorded and reported; with none it reads no run file and starts no process
- A watcher pass visits only runs that were open before it listed the windows and still hold their name: one started during a slow exit report is missing from that listing and would be written off as lost
- A watcher pass handles sessions side by side and one session's runs in turn; a session's status line is set after its own reports
- The agent never receives output with an exit report; people get the masked last lines as a UI-only part
- A deleted session's process family is listed before the hangup: a child whose parent the hangup ended can no longer be traced to the window
- A deleted session's secrets are forgotten only after the watcher pass under way, which still masks with them

State:
- Per process under $GIGACHAD_TOOLS_STATE_DIR/terminal/<session key>/ (variable unset: under genai-host's own state directory): record, masked log, exit code, reported mark
- In memory: secret values for a second masking pass, pattern watches, last reported counts; a restart loses them
- In memory, filled from disk at start: the unsettled runs and every session that has a run
- In memory: the ids of sessions deleted since the start, which the watcher skips

Facts:
- A slow report delays no other session's report within the same pass, but the next pass waits for it, as `poll` joins a running pass
- A deleted session's process that left both the window's kernel session and its parent (a daemon) lives on, as other threads may use it; so does a background process that outlived its already finished run
- A tool call under way when its session is deleted cleans up again once it returns, as a start could leave a process behind the cleanup
- Run files are loaded once at start: a run another genai-host starts later in the same state directory is not watched here
- The shell that copies a window's output opens the FIFO read-write before write-only, because a plain open for writing waits for good when the runner is gone
- That shell writes one newline first; the runner holds the FIFO open until it reads it and keeps it out of the log
- Copying with a read-write descriptor alone would hang too: a full FIFO whose only reader is the copier never reports a broken pipe
- A finished run's window, and with it its name, stays taken for about 2 s after the exit code: the runner's drain timeout still keeps it alive
- A finished run's files are deleted only when a new run of the same name starts in the session or the session is deleted
- The runner loads this file with a filtered environment that lacks GIGACHAD_TOOLS_STATE_DIR: it must take its directory from its arguments, not from the module's default
- A failed secret lookup repeats the given name or handle in the error to the model, so a value passed there by mistake is echoed
- A process whose window is gone without an exit code counts as lost, but only 5 s after its start
- The tmux server is started in its own systemd scope, otherwise restarting the service would kill every process; where no scope can be had (a preview), genai-host ends the tmux server at its own shutdown
- The end of the masked output is held back until more arrives, so a secret split across two chunks is still caught
- After a restart a pattern watches only new output; earlier lines are not checked again
- A stopped process is not reported: its exit is in the result of the stop

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolsStateDir`](#interface-toolsStateDir) | constant | ×2 | ×2 | The tool server's state (`terminal/`, `tool-server.json`): one per genai-host, so production sets its own. | `genai-host/src/tools/process.ts:74` |
| [`endSessionTerminals`](#interface-endSessionTerminals) | function | ×1 | ×1 | `ProcessTools.endSession` of the production `terminal` tool. | `genai-host/src/tools/process.ts:120-122` |
| [`endTerminals`](#interface-endTerminals) | function | ×1 | ×1 | End the tmux server at `tmuxSocketPath` and every process in it; no server running is fine. | `genai-host/src/tools/process.ts:125-127` |
| [`processTools`](#interface-processTools) | constant | ×1 | ×1 | The `terminal` tool with the production state directory and tmux socket; its watcher runs for genai-host's lifetime. | `genai-host/src/tools/process.ts:114-117` |
| [`runningTerminal`](#interface-runningTerminal) | function | ×1 | ×1 | Where the running processes of `session` can be attached to, null when none runs. | `genai-host/src/tools/process.ts:137-144` |
| [`ProcessTools`](#interface-ProcessTools) | type | ×0 | ×0 |  | `genai-host/src/tools/process.ts:63-71` |
| [`ProcessToolsOptions`](#interface-ProcessToolsOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/process.ts:53-61` |
| [`RunningTerminal`](#interface-RunningTerminal) | type | ×0 | ×0 | What `tmux -S &lt;socketPath> attach -t &lt;session>` needs. | `genai-host/src/tools/process.ts:130` |
| [`createProcessTools`](#interface-createProcessTools) | function | ×0 | ×0 | The `terminal` tool over `options`, and its watcher, already running. | `genai-host/src/tools/process.ts:193-589` |

<a id="interface-toolsStateDir"></a>

**`toolsStateDir`** · `genai-host/src/tools/process.ts:74` · constant · ×2 files · ×2 uses

```ts
export const toolsStateDir
```

The tool server's state (`terminal/`, `tool-server.json`): one per genai-host, so production sets its own.

<a id="interface-endSessionTerminals"></a>

**`endSessionTerminals`** · `genai-host/src/tools/process.ts:120-122` · function · ×1 files · ×1 uses

```ts
export async function endSessionTerminals(session: SessionId): Promise<void>
```

`ProcessTools.endSession` of the production `terminal` tool.

<a id="interface-endTerminals"></a>

**`endTerminals`** · `genai-host/src/tools/process.ts:125-127` · function · ×1 files · ×1 uses

```ts
export async function endTerminals(tmuxSocketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<void>
```

End the tmux server at `tmuxSocketPath` and every process in it; no server running is fine.

<a id="interface-processTools"></a>

**`processTools`** · `genai-host/src/tools/process.ts:114-117` · constant · ×1 files · ×1 uses

```ts
export const processTools: ToolFactory
```

The `terminal` tool with the production state directory and tmux socket; its watcher runs for genai-host's lifetime.

<a id="interface-runningTerminal"></a>

**`runningTerminal`** · `genai-host/src/tools/process.ts:137-144` · function · ×1 files · ×1 uses

```ts
export async function runningTerminal(session: SessionId, socketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<RunningTerminal | null>
```

Where the running processes of `session` can be attached to, null when none runs.

<a id="interface-ProcessTools"></a>

**`ProcessTools`** · `genai-host/src/tools/process.ts:63-71` · type · ×0 files · ×0 uses

```ts
export type ProcessTools
```

<a id="interface-ProcessToolsOptions"></a>

**`ProcessToolsOptions`** · `genai-host/src/tools/process.ts:53-61` · type · ×0 files · ×0 uses

```ts
export type ProcessToolsOptions
```

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `genai-host/src/tools/process.ts:130` · type · ×0 files · ×0 uses

```ts
export type RunningTerminal
```

What `tmux -S <socketPath> attach -t <session>` needs.

<a id="interface-createProcessTools"></a>

**`createProcessTools`** · `genai-host/src/tools/process.ts:193-589` · function · ×0 files · ×0 uses

```ts
export function createProcessTools(deps: ToolDeps, options: ProcessToolsOptions): ProcessTools
```

The `terminal` tool over `options`, and its watcher, already running.
