# `genai-host/src/tools/process.ts`

The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends.

An agent starts servers, builds or watchers here, and the user can attach to the same tmux window. The tool and its watcher run in genai-host; a small runner, this same file started inside each tmux window, runs the command, masks secrets in its output and records the exit code.

Consumes:
- tmux, mkfifo, bash and ps, and systemd-run where available
- Secrets resolved by name or handle for the calling role
- The engine's context injection, with a wake line as fallback

Provides:
- Start, logs, send, keys, stop and list for the calling session's processes
- Reports of an exit or of output matching a pattern, without the output itself
- The last 20 masked output lines of an exit as a UI-only part for people
- The number of running processes as the thread's status line
- The end of a deleted thread's processes and files
- A process gets `MEMORY_STORE_SESSION`, the calling session

Invariants:
- Secret values reach the runner only over a one-shot, owner-only socket
- Output is masked before it reaches the log on disk
- A session that only reads its workspace may not start, send or press keys
- A process is finished only when its exit file exists
- Each exit is reported at most once

State:
- Per process under the tools state directory: record, masked log, exit code, reported mark
- In memory: secret values, pattern watches, last reported counts

Facts:
- The reported mark is written before the report, so a report that fails is not sent again; an injection failing as `unavailable` is only logged
- Any failure of the tmux window listing reads as no windows, so runs older than 5 s are then recorded as `lost` for good
- After a restart a `notify` watch starts at the log's current end: lines printed while genai-host was down never match
- A run is watched before its window exists, held running by the 5 s grace; a start that fails leaves the record, later reported lost
- The tmux server is started in its own systemd scope, otherwise restarting the service would kill every process
- A stopped process is not reported: its exit is in the result of the stop

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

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
| [`toolsStateDir`](#interface-toolsStateDir) | constant | ×5 | ×5 | The tool server's state (`terminal/`, `tool-server.json`): one per genai-host, so production sets its own. | `genai-host/src/tools/process.ts:79` |
| [`endSessionTerminals`](#interface-endSessionTerminals) | function | ×1 | ×1 | `ProcessTools.endSession` of the production `terminal` tool. | `genai-host/src/tools/process.ts:125-127` |
| [`endTerminals`](#interface-endTerminals) | function | ×1 | ×1 | End the tmux server at `tmuxSocketPath` and every process in it; no server running is fine. | `genai-host/src/tools/process.ts:130-132` |
| [`processTools`](#interface-processTools) | constant | ×1 | ×1 | The `terminal` tool with the production state directory and tmux socket; its watcher runs for genai-host's lifetime. | `genai-host/src/tools/process.ts:119-122` |
| [`runningTerminal`](#interface-runningTerminal) | function | ×1 | ×1 | Where the running processes of `session` can be attached to, null when none runs. | `genai-host/src/tools/process.ts:142-149` |
| [`ProcessTools`](#interface-ProcessTools) | type | ×0 | ×0 |  | `genai-host/src/tools/process.ts:68-76` |
| [`ProcessToolsOptions`](#interface-ProcessToolsOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/process.ts:56-66` |
| [`RunningTerminal`](#interface-RunningTerminal) | type | ×0 | ×0 | What `tmux -S &lt;socketPath> attach -t &lt;session>` needs. | `genai-host/src/tools/process.ts:135` |
| [`createProcessTools`](#interface-createProcessTools) | function | ×0 | ×0 | The `terminal` tool over `options`, and its watcher, already running. | `genai-host/src/tools/process.ts:198-598` |

<a id="interface-toolsStateDir"></a>

**`toolsStateDir`** · `genai-host/src/tools/process.ts:79` · constant · ×5 files · ×5 uses

```ts
export const toolsStateDir
```

The tool server's state (`terminal/`, `tool-server.json`): one per genai-host, so production sets its own.

<a id="interface-endSessionTerminals"></a>

**`endSessionTerminals`** · `genai-host/src/tools/process.ts:125-127` · function · ×1 files · ×1 uses

```ts
export async function endSessionTerminals(session: SessionId): Promise<void>
```

`ProcessTools.endSession` of the production `terminal` tool.

<a id="interface-endTerminals"></a>

**`endTerminals`** · `genai-host/src/tools/process.ts:130-132` · function · ×1 files · ×1 uses

```ts
export async function endTerminals(tmuxSocketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<void>
```

End the tmux server at `tmuxSocketPath` and every process in it; no server running is fine.

<a id="interface-processTools"></a>

**`processTools`** · `genai-host/src/tools/process.ts:119-122` · constant · ×1 files · ×1 uses

```ts
export const processTools: ToolFactory
```

The `terminal` tool with the production state directory and tmux socket; its watcher runs for genai-host's lifetime.

<a id="interface-runningTerminal"></a>

**`runningTerminal`** · `genai-host/src/tools/process.ts:142-149` · function · ×1 files · ×1 uses

```ts
export async function runningTerminal(session: SessionId, socketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<RunningTerminal | null>
```

Where the running processes of `session` can be attached to, null when none runs.

<a id="interface-ProcessTools"></a>

**`ProcessTools`** · `genai-host/src/tools/process.ts:68-76` · type · ×0 files · ×0 uses

```ts
export type ProcessTools
```

<a id="interface-ProcessToolsOptions"></a>

**`ProcessToolsOptions`** · `genai-host/src/tools/process.ts:56-66` · type · ×0 files · ×0 uses

```ts
export type ProcessToolsOptions
```

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `genai-host/src/tools/process.ts:135` · type · ×0 files · ×0 uses

```ts
export type RunningTerminal
```

What `tmux -S <socketPath> attach -t <session>` needs.

<a id="interface-createProcessTools"></a>

**`createProcessTools`** · `genai-host/src/tools/process.ts:198-598` · function · ×0 files · ×0 uses

```ts
export function createProcessTools(deps: ToolDeps, options: ProcessToolsOptions): ProcessTools
```

The `terminal` tool over `options`, and its watcher, already running.
