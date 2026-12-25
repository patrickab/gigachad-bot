# `packages/agent-factory/src/agents/role-child.ts`

Runs the read-only agents (reviewer, orchestrator, architect, scout, committer) and returns how each run ended.

These agents read a checkout but must never change it. A run leases a working folder, starts the agent either as a thread of the agent engine or in a warm Pi process, collects its events and undoes the changes it made to files git does not ignore. Callers get the events, the end state, the list of changed files and, on the engine, a typed result.

Consumes:
- The pool of reading folders: a bare checkout at a detached commit, nothing installed, never a coder's pi-slot
- The agent engine when the configuration runs agents on it and it can be reached, else the Pi host of the folder
- The role's file, its composed context and the machine's tool server for its tools
- The machine's global place file and the repository's committed `.agents/place.md`, layered with the role file into a new thread's setup

Provides:
- One run of a read-only role with automatic reruns after the provider's rate limit
- An end that reads `failed` with the provider's message when the run's last answer ended on a provider error, on Pi as on the engine; on Pi a run that recovered after an error reads `settled`
- The folder put back when the agent changed it, with the changed paths reported so callers can void the run; a changed file that git ignores is neither noticed nor put back
- The lease of a reading folder around a run, released whatever happens; a session gets its last folder back while it is free
- The recorded wait for that folder, with the reading folders then in use (its own included) and their cap
- A tool server wrapper that writes a thread's record before its first turn, as its tool grant is bound; a thread without a grant, such as the committer's, gets no record

Invariants:
- The folder must be at a detached checkout: with a branch checked out, a merge during the run would look like the agent's edit
- The agent launch is recorded before the agent starts, reruns included
- A resumed session keeps the system prompt file written when it started, whatever the role's prompt says now; only a missing file is written again
- Scout, reviewer, architect and committer calls each start their own thread and revoke it afterwards, so a reviewer never sees an earlier review's diff; the orchestrator keeps its thread
- The `factory` tools of a thread come from the role file, never from what a place file asks
- The run's harness, model and thinking level win over every place file; a run without a thinking level, such as a scout's, takes the one a place file sets
- An engine error during a turn ends the run as failed instead of throwing, so the folder is still compared and put back

State:
- `system-prompt.md` in the session folder
- The wait for a leased folder, held in memory and reported with the first run in that lease only

Facts:
- The Pi host itself answers `settled` for a run a provider error ended; this file turns that into `failed` from the last assistant message
- Runs have no time limit: only a cancel ends one early
- Five reruns wait from one minute doubling, about 31 minutes in all; `FACTORY_RATE_LIMIT_WAIT_MS` sets the first wait
- On the engine, events are delivered only after the turn ended; on Pi they arrive live
- A turn whose typed result is missing or invalid is asked for it outside the conversation, and that cost is recorded with the session; a turn that ended on an error or a cancel is not asked
- A first turn that failed counts as completed, without usage, when the thread still gave its typed result on being asked
- The global place file is resolved from `$HOME` at each start, because the library default keeps the home the process started with, which breaks tests with their own home
- A grant left over from a failed start must be revoked here, or the machine-wide tool server keeps it for its lifetime
- The typed result is always null on Pi, so callers must also handle plain text

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](../pool/reading-folders.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`composedPrompt`](#interface-composedPrompt) | constant | ×6 | ×6 |  | `packages/agent-factory/src/agents/role-child.ts:236` |
| [`withRoleSlot`](#interface-withRoleSlot) | function | ×6 | ×6 | Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued. `run`… | `packages/agent-factory/src/agents/role-child.ts:186-201` |
| [`runRoleChild`](#interface-runRoleChild) | function | ×5 | ×6 | A read-only role child in its reading folder's host. No time limit: only a cancel (an abort) ends it early. | `packages/agent-factory/src/agents/role-child.ts:209-218` |
| [`ComposedPrompt`](#interface-ComposedPrompt) | type | ×4 | ×6 | A composed message and its volatile parts, to record with the launch. | `packages/agent-factory/src/agents/role-child.ts:234` |
| [`RoleRun`](#interface-RoleRun) | interface | ×2 | ×4 | A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).… | `packages/agent-factory/src/agents/role-child.ts:151-158` |
| [`RATE_LIMIT_RETRIES`](#interface-RATE_LIMIT_RETRIES) | constant | ×1 | ×2 | Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all. | `packages/agent-factory/src/agents/role-child.ts:63` |
| [`RoleLaunch`](#interface-RoleLaunch) | interface | ×1 | ×1 | A read-only role child (`pi/reviewer-tool.ts`) in a reading folder it may read, not change. | `packages/agent-factory/src/agents/role-child.ts:86-118` |
| [`rateLimitError`](#interface-rateLimitError) | function | ×1 | ×1 | The provider's rate-limit error that ended the child's run, null when its run did not end on one. | `packages/agent-factory/src/agents/role-child.ts:128-131` |
| [`rateLimitWaitMs`](#interface-rateLimitWaitMs) | constant | ×1 | ×1 | The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first. | `packages/agent-factory/src/agents/role-child.ts:134` |
| [`recordingToolServer`](#interface-recordingToolServer) | function | ×1 | ×1 | The tool server's `factory` server for one thread start, writing the thread's record as its grant is bound, before the… | `packages/agent-factory/src/agents/role-child.ts:462-487` |
| [`threadPlaces`](#interface-threadPlaces) | constant | ×1 | ×1 | The places a new factory thread resolves in: the global place file and the workspace's project place file. The global… | `packages/agent-factory/src/agents/role-child.ts:83` |
| [`waitUnlessCancelled`](#interface-waitUnlessCancelled) | function | ×1 | ×1 | Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end. | `packages/agent-factory/src/agents/role-child.ts:137-144` |
| [`RoleSlotRequest`](#interface-RoleSlotRequest) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/role-child.ts:162-174` |

<a id="interface-composedPrompt"></a>

**`composedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:236` · constant · ×6 files · ×6 uses

```ts
export const composedPrompt
```

<a id="interface-withRoleSlot"></a>

**`withRoleSlot`** · `packages/agent-factory/src/agents/role-child.ts:186-201` · function · ×6 files · ×6 uses

```ts
export async function withRoleSlot<T>(request: RoleSlotRequest, run: (slot: PiSlot, folder: string) => Promise<T>): Promise<T | null>
```

Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued.
`run` gets the folder its prompts name and read: the request's session folder, else the leased one.

<a id="interface-runRoleChild"></a>

**`runRoleChild`** · `packages/agent-factory/src/agents/role-child.ts:209-218` · function · ×5 files · ×6 uses

```ts
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null>
```

A read-only role child in its reading folder's host. No time limit: only a cancel (an abort) ends it early.
- A run that ends on a rate limit runs again in the same session and slot after a growing wait; after
  `RATE_LIMIT_RETRIES` the last run is answered as it is
- Null: cancelled between runs

<a id="interface-ComposedPrompt"></a>

**`ComposedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:234` · type · ×4 files · ×6 uses

```ts
export type ComposedPrompt
```

A composed message and its volatile parts, to record with the launch.

<a id="interface-RoleRun"></a>

**`RoleRun`** · `packages/agent-factory/src/agents/role-child.ts:151-158` · interface · ×2 files · ×4 uses

```ts
export interface RoleRun
```

A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
`isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
`handoff`: a thread turn's output, valid against its schema; null on Pi and for a turn that ended without one.

<a id="interface-RATE_LIMIT_RETRIES"></a>

**`RATE_LIMIT_RETRIES`** · `packages/agent-factory/src/agents/role-child.ts:63` · constant · ×1 files · ×2 uses

```ts
export const RATE_LIMIT_RETRIES
```

Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all.

<a id="interface-RoleLaunch"></a>

**`RoleLaunch`** · `packages/agent-factory/src/agents/role-child.ts:86-118` · interface · ×1 files · ×1 uses

```ts
export interface RoleLaunch
```

A read-only role child (`pi/reviewer-tool.ts`) in a reading folder it may read, not change.

<a id="interface-rateLimitError"></a>

**`rateLimitError`** · `packages/agent-factory/src/agents/role-child.ts:128-131` · function · ×1 files · ×1 uses

```ts
export function rateLimitError(events: readonly PiEvent[]): string | null
```

The provider's rate-limit error that ended the child's run, null when its run did not end on one.

<a id="interface-rateLimitWaitMs"></a>

**`rateLimitWaitMs`** · `packages/agent-factory/src/agents/role-child.ts:134` · constant · ×1 files · ×1 uses

```ts
export const rateLimitWaitMs
```

The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first.

<a id="interface-recordingToolServer"></a>

**`recordingToolServer`** · `packages/agent-factory/src/agents/role-child.ts:462-487` · function · ×1 files · ×1 uses

```ts
export async function recordingToolServer(grant: { role: string; tools: readonly string[] }, record: ThreadRecord): Promise<{ server: ToolServer; revokeUnsettled(): Promise<void> }>
```

The tool server's `factory` server for one thread start, writing the thread's record as its grant is bound, before
the first run. It issues `grant` whatever the places asked of it: the factory's tools are its own.
`revokeUnsettled`: after a failed start, revokes the grant unless it was bound or revoked: the machine-wide tool
server would keep it for the life of its process (runRole revokes its own failures).

<a id="interface-threadPlaces"></a>

**`threadPlaces`** · `packages/agent-factory/src/agents/role-child.ts:83` · constant · ×1 files · ×1 uses

```ts
export const threadPlaces
```

The places a new factory thread resolves in: the global place file and the workspace's project place file. The
global file is named from `$HOME` at each start, since harness-bridge's default and Bun's `homedir()` keep the home
the process started with: a test's own home then holds.

<a id="interface-waitUnlessCancelled"></a>

**`waitUnlessCancelled`** · `packages/agent-factory/src/agents/role-child.ts:137-144` · function · ×1 files · ×1 uses

```ts
export async function waitUnlessCancelled(ms: number, cancelled: () => boolean): Promise<boolean>
```

Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end.

<a id="interface-RoleSlotRequest"></a>

**`RoleSlotRequest`** · `packages/agent-factory/src/agents/role-child.ts:162-174` · interface · ×0 files · ×0 uses

```ts
export interface RoleSlotRequest
```
