# `genai-host/src/tools/process.ts`

The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends.

An agent starts servers, builds or watchers here, and the user can attach to the same tmux window. The tool and its watcher run in genai-host; a small runner, this same file started inside each tmux window, runs the command, masks secrets in its output and records the exit code.

Consumes:
- tmux, mkfifo, bash and ps, and systemd user scopes where available
- The command environment of childEnv.ts: what agents' shells find, without genai-host's own settings
- Secrets resolved by name or handle for the calling role
- The engine's context injection, with a wake line as fallback

Provides:
- Start, logs, send, keys, stop and list for the calling session's processes
- Reports of an exit or of output matching a pattern, without the output itself
- The last 20 masked output lines of an exit as a UI-only part for the user, and an error notice for a non-zero exit
- The number of running processes as the thread's status line
- Where the running processes of a session can be attached to
- The state directory of genai-host's tools (GIGACHAD_TOOLS_STATE_DIR)
- The end of a deleted thread's processes and files
- A process gets `MEMORY_STORE_SESSION`, so a finding recorded there names the session

Invariants:
- The runner is the only reader of a process's output and masks secrets before a byte reaches the log on disk
- Secret values reach the runner only over a one-shot owner-only socket, never through argv, files or tmux's environment
- tmux and the commands get a child environment without genai-host's tokens and provider keys
- The runner starts with `--no-env-file`: Bun would load the working directory's `.env` files and the command would inherit what they set
- A run is complete only when its `.exit` file exists, not because output went quiet
- `stop` writes `.reported` before the process ends, else a pass reports the exit too; a stop that cannot close the window removes it again
- Text injected or woken into the agent does not hold process output; the output of an exit goes only into the user's `processExit` part
- An injection with a key may wait as long as the agent's tool call, so neither a watcher pass nor a session's deletion may wait for it
- A tmux that cannot list its windows is not one without windows: only its no-server answer means none, otherwise the pass judges nothing and the ops that need the listing fail
- A run is recorded `lost` only when its window was open before tmux was asked, it is missing from the answer and the run is older than 5 seconds
- A new start ends the pending exit report of the name's earlier run, and a failed start removes every file of the run, `.notify-offset` included
- A session that only reads its workspace may not start, send or press keys

State:
- Per run under the tools state directory: record, masked log, exit code, reported mark and notify offset
- In memory: secret values, retry delays, refusal counts and first-refusal times, last reported counts, watched runs, starts and exit reports under way

Facts:
- The reported mark is written after the agent got the report or the report was given up; a report failing as `unavailable`, `outdated` or `client_outdated` is retried with doubling delays up to 60 s, and a restart reports unmarked exits again
- A report failing with any other error is logged and given up at once
- A report is dropped as refused for good only when it was refused at least 5 times as `unavailable` while the engine still answered for the session, since each try may start a failing turn, and the first of those refusals is `minRefusalSpanMs` old
- `minRefusalSpanMs` is 5 minutes in the default options, so that a Pi that cannot start for a while does not lose the report; options that leave it out drop after the 5th refusal
- genai-host also masks what it sends, which catches a value that escape sequences split in the log; those values are lost with a restart
- The notify offset survives a restart, so matching lines printed while genai-host was down still wake the agent; without a stored offset the log is watched from its end
- The tmux server runs outside a session's read-only mount, which is why a reading session may not start or type
- A daemon that left both the window's kernel session and its ancestry outlives the deleted session
- Status counts live in memory, so a restart reports every session with runs again and clears stale lines
- The status key `agent-proc` is read by the frontend's thread view and composer
- Terminals outlive genai-host only in systemd user scopes; without one the `onClose` hook ends them
- The tmux server is started in its own systemd scope, otherwise restarting the service would kill every process
- A socket path too long for Linux moves tmux's socket into a short folder under the temp folder
- A stopped process is not reported: its exit is in the result of the stop
- A run is watched only once its window is open; while a start is under way, another `start` or a `stop` of the same name is refused

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/engine/agents.ts`](../engine/agents.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/findings.ts`](findings.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](zettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolsStateDir`](#interface-toolsStateDir) | constant | ×5 | ×5 |  | `genai-host/src/tools/process.ts:43` |
| [`processTools`](#interface-processTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/process.ts:95` |
| [`runningTerminal`](#interface-runningTerminal) | function | ×1 | ×1 | Where the running processes of `session` can be attached to, null when none runs. | `genai-host/src/tools/process.ts:123-130` |
| [`ProcessTools`](#interface-ProcessTools) | type | ×0 | ×0 |  | `genai-host/src/tools/process.ts:33-41` |
| [`ProcessToolsOptions`](#interface-ProcessToolsOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/process.ts:21-31` |
| [`RunningTerminal`](#interface-RunningTerminal) | type | ×0 | ×0 | What `tmux -S &lt;socketPath> attach -t &lt;session>` needs. | `genai-host/src/tools/process.ts:116` |
| [`createProcessTools`](#interface-createProcessTools) | function | ×0 | ×0 | The `terminal` tool over `options`; exits and `notify` matches are reported from `canReport` on. | `genai-host/src/tools/process.ts:196-716` |
| [`endTerminals`](#interface-endTerminals) | function | ×0 | ×0 | Ends the tmux server at `tmuxSocketPath`, if one runs, with every process in it. | `genai-host/src/tools/process.ts:111-113` |
| [`registerProcessTools`](#interface-registerProcessTools) | function | ×0 | ×0 | The `terminal` tool over `options`; its processes end with their session and, without a user scope to outlive it, with… | `genai-host/src/tools/process.ts:98-108` |
| [`tmuxSocketPathIn`](#interface-tmuxSocketPathIn) | function | ×0 | ×0 | tmux's socket in `directory`, else, as in a review preview's long state folder, in a short folder of its own. | `genai-host/src/tools/process.ts:49-54` |

<a id="interface-toolsStateDir"></a>

**`toolsStateDir`** · `genai-host/src/tools/process.ts:43` · constant · ×5 files · ×5 uses

```ts
export const toolsStateDir
```

<a id="interface-processTools"></a>

**`processTools`** · `genai-host/src/tools/process.ts:95` · constant · ×1 files · ×1 uses

```ts
export const processTools: ToolFactory
```

<a id="interface-runningTerminal"></a>

**`runningTerminal`** · `genai-host/src/tools/process.ts:123-130` · function · ×1 files · ×1 uses

```ts
export async function runningTerminal(session: SessionId, socketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<RunningTerminal | null>
```

Where the running processes of `session` can be attached to, null when none runs.

<a id="interface-ProcessTools"></a>

**`ProcessTools`** · `genai-host/src/tools/process.ts:33-41` · type · ×0 files · ×0 uses

```ts
export type ProcessTools
```

<a id="interface-ProcessToolsOptions"></a>

**`ProcessToolsOptions`** · `genai-host/src/tools/process.ts:21-31` · type · ×0 files · ×0 uses

```ts
export type ProcessToolsOptions
```

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `genai-host/src/tools/process.ts:116` · type · ×0 files · ×0 uses

```ts
export type RunningTerminal
```

What `tmux -S <socketPath> attach -t <session>` needs.

<a id="interface-createProcessTools"></a>

**`createProcessTools`** · `genai-host/src/tools/process.ts:196-716` · function · ×0 files · ×0 uses

```ts
export function createProcessTools(deps: ToolDeps, options: ProcessToolsOptions, canReport: Promise<void> = Promise.resolve()): ProcessTools
```

The `terminal` tool over `options`; exits and `notify` matches are reported from `canReport` on.

<a id="interface-endTerminals"></a>

**`endTerminals`** · `genai-host/src/tools/process.ts:111-113` · function · ×0 files · ×0 uses

```ts
export async function endTerminals(tmuxSocketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<void>
```

Ends the tmux server at `tmuxSocketPath`, if one runs, with every process in it.

<a id="interface-registerProcessTools"></a>

**`registerProcessTools`** · `genai-host/src/tools/process.ts:98-108` · function · ×0 files · ×0 uses

```ts
export function registerProcessTools(deps: ToolDeps, options: ProcessToolsOptions, hasUserScope = canUseUserScope()): Tool[]
```

The `terminal` tool over `options`; its processes end with their session and, without a user scope to outlive it, with genai-host.

<a id="interface-tmuxSocketPathIn"></a>

**`tmuxSocketPathIn`** · `genai-host/src/tools/process.ts:49-54` · function · ×0 files · ×0 uses

```ts
export function tmuxSocketPathIn(directory: string): string
```

tmux's socket in `directory`, else, as in a review preview's long state folder, in a short folder of its own.
