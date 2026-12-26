# `packages/agent-factory/src/agents/role-child.ts`

Runs the read-only agents (reviewer, orchestrator, architect, scout, committer) as threads of the agent engine.

These agents read a checkout but must never change it. A run leases a working folder, starts the agent as a thread of the agent engine, collects its events and undoes the changes it made to files git does not ignore.

Consumes:
- The pool of reading folders: a bare checkout at a detached commit, nothing installed, never a coder's pi-slot
- The agent engine, which every run is a thread of
- The session's recorded threads
- The role's file, its composed context, the thread definition and read decision of `thread-agent.ts` and the machine's tool server for its tools
- The thread follower of `thread-transcript.ts` for a thread run's live events and run facts
- The thread measurement of `pool/agent-usage.ts` for what a thread's process used
- From the caller, optionally a handoff check (`takeHandoff`) and a step hook (`afterStep`)

Provides:
- One run of a read-only role with automatic reruns after the provider's rate limit
- A handoff the caller's check refuses goes back to the same thread with the refusal, at most twice; the run then answers the last refusal
- An end that reads `failed` with the provider's message when the turn ended on a provider error
- An end that reads `failed` with the reason when the engine cannot be reached, so callers block as for a refused start
- The folder put back when the agent changed it, with the changed paths reported so callers can void the run; a changed file that git ignores is neither noticed nor put back
- The lease of a reading folder around a run, released whatever happens; a session gets its last folder back while it is free
- The recorded wait for that folder, with the reading folders then in use and their cap
- A tool server wrapper that writes a new thread's thread record as its tool grant is bound, before its first turn; a thread without a grant, such as the committer's, gets no thread record
- An engine wrapper that names each session it creates in the record of factory agent threads, also used for coders
- `<factoryHome>/agent-threads`: one engine session id per line, never removed, which gigachad's backend reads to keep factory agents out of the owner's sessions
- Ending what a dead launcher left on a thread, and attaching hooks to a thread as it was created, both also used for coders

Invariants:
- The folder must be at a detached checkout: with a branch checked out, a merge during the run would look like the agent's edit
- The agent launch is recorded before the agent starts, reruns included; a run refused for an unreachable engine records none
- A resumed session keeps the system prompt file written when it started; only a missing file is written again
- A new thread's first message is the prompt alone, and no place file applies to it
- Every thread record written here names the release that launched the run
- A thread is named in `agent-threads` when the engine creates it, not when a tool grant is bound: a role without a factory tool gets no grant
- A thread that cannot be added to `agent-threads` fails its start: unrecorded, it would appear among the owner's sessions
- A resumed thread has its pending messages taken back and its running turn interrupted, then gets its run hooks attached, is followed and is measured before the turn is sent
- Scout, reviewer, architect and committer calls each start their own thread and revoke it afterwards; the orchestrator keeps its thread
- An engine error during a turn ends the run as failed instead of throwing, so the folder is still compared and put back

State:
- `system-prompt.md` in the session folder
- `agent-threads` in the factory home, mode 0600, appended one line per new thread
- The wait for a leased folder, held in memory and reported with the first run in that lease only

Facts:
- `beforeTool` ranges unranged reads; it also gates every call that can write, so a turn sent without it attached waits at the first such call
- Whether a thread has `afterStep` is fixed at its creation: one created without it refuses it with `invalid_input` and is attached without it
- A thread created without any hook (earlier release) refuses the attach and runs on with compacted whole-file reads
- A refusal is a `FactoryError` thrown by the check; other errors propagate
- A correction turn without a handoff leaves the earlier refusal standing
- Taking back skips a message the running turn took meanwhile (`not_found` or `conflict`)
- Runs have no time limit: only a cancel ends one early
- Five reruns wait from one minute doubling, about 31 minutes in all; `FACTORY_RATE_LIMIT_WAIT_MS` sets the first wait
- A turn whose typed result is missing or invalid is asked for it outside the conversation, and that cost is recorded with the session
- A first turn that failed counts as completed, without usage, when the thread still gave its typed result on being asked
- A grant left over from a failed start must be revoked here, or the machine-wide tool server keeps it for its lifetime
- A turn can end without a typed result, so callers must handle a null handoff

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](../pool/reading-folders.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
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
| [`composedPrompt`](#interface-composedPrompt) | constant | ×6 | ×6 |  | `packages/agent-factory/src/agents/role-child.ts:260` |
| [`withRoleSlot`](#interface-withRoleSlot) | function | ×6 | ×6 | Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued. `run`… | `packages/agent-factory/src/agents/role-child.ts:203-218` |
| [`runRoleChild`](#interface-runRoleChild) | function | ×5 | ×5 | A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early. | `packages/agent-factory/src/agents/role-child.ts:226-242` |
| [`ComposedPrompt`](#interface-ComposedPrompt) | type | ×4 | ×6 | A composed message and its volatile parts, to record with the launch. | `packages/agent-factory/src/agents/role-child.ts:258` |
| [`RoleLaunch`](#interface-RoleLaunch) | interface | ×2 | ×2 | A read-only role child in a reading folder it may read, not change. | `packages/agent-factory/src/agents/role-child.ts:97-133` |
| [`RoleRun`](#interface-RoleRun) | interface | ×2 | ×2 | A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).… | `packages/agent-factory/src/agents/role-child.ts:167-175` |
| [`RATE_LIMIT_RETRIES`](#interface-RATE_LIMIT_RETRIES) | constant | ×1 | ×2 | Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all. | `packages/agent-factory/src/agents/role-child.ts:76` |
| [`attachAsCreated`](#interface-attachAsCreated) | function | ×1 | ×1 | Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good. | `packages/agent-factory/src/agents/role-child.ts:508-516` |
| [`endLeftRun`](#interface-endLeftRun) | function | ×1 | ×1 | Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts. | `packages/agent-factory/src/agents/role-child.ts:485-489` |
| [`rateLimitError`](#interface-rateLimitError) | function | ×1 | ×1 | The provider's rate-limit error that ended the child's run, null when its run did not end on one. | `packages/agent-factory/src/agents/role-child.ts:143-146` |
| [`rateLimitWaitMs`](#interface-rateLimitWaitMs) | constant | ×1 | ×1 | The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first. | `packages/agent-factory/src/agents/role-child.ts:149` |
| [`recordingEngine`](#interface-recordingEngine) | function | ×1 | ×1 | `engine`, naming each session it creates in the lasting record of factory agent threads before anything is sent to it. | `packages/agent-factory/src/agents/role-child.ts:590-603` |
| [`recordingToolServer`](#interface-recordingToolServer) | function | ×1 | ×1 | The tool server's `factory` server for one thread start, recording the new thread as its grant is bound, before the… | `packages/agent-factory/src/agents/role-child.ts:562-587` |
| [`takeBackPending`](#interface-takeBackPending) | function | ×1 | ×1 | Takes the thread's pending messages back, so none of them starts a turn; answers their texts. | `packages/agent-factory/src/agents/role-child.ts:492-505` |
| [`waitUnlessCancelled`](#interface-waitUnlessCancelled) | function | ×1 | ×1 | Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end. | `packages/agent-factory/src/agents/role-child.ts:152-159` |
| [`RoleSlotRequest`](#interface-RoleSlotRequest) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/role-child.ts:179-191` |

<a id="interface-composedPrompt"></a>

**`composedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:260` · constant · ×6 files · ×6 uses

```ts
export const composedPrompt
```

<a id="interface-withRoleSlot"></a>

**`withRoleSlot`** · `packages/agent-factory/src/agents/role-child.ts:203-218` · function · ×6 files · ×6 uses

```ts
export async function withRoleSlot<T>(request: RoleSlotRequest, run: (slot: PiSlot, folder: string) => Promise<T>): Promise<T | null>
```

Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued.
`run` gets the folder its prompts name and read: the request's session folder, else the leased one.

<a id="interface-runRoleChild"></a>

**`runRoleChild`** · `packages/agent-factory/src/agents/role-child.ts:226-242` · function · ×5 files · ×5 uses

```ts
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null>
```

A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early.
- A run that ends on a rate limit runs again in the same session and slot after a growing wait; after
  `RATE_LIMIT_RETRIES` the last run is answered as it is
- Null: cancelled between runs

<a id="interface-ComposedPrompt"></a>

**`ComposedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:258` · type · ×4 files · ×6 uses

```ts
export type ComposedPrompt
```

A composed message and its volatile parts, to record with the launch.

<a id="interface-RoleLaunch"></a>

**`RoleLaunch`** · `packages/agent-factory/src/agents/role-child.ts:97-133` · interface · ×2 files · ×2 uses

```ts
export interface RoleLaunch
```

A read-only role child in a reading folder it may read, not change.

<a id="interface-RoleRun"></a>

**`RoleRun`** · `packages/agent-factory/src/agents/role-child.ts:167-175` · interface · ×2 files · ×2 uses

```ts
export interface RoleRun
```

A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
`isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
`handoff`: a turn's output, valid against its schema; null for a turn that ended without one.
`refusal`: why `takeHandoff` refused the last handoff and no later one was taken.

<a id="interface-RATE_LIMIT_RETRIES"></a>

**`RATE_LIMIT_RETRIES`** · `packages/agent-factory/src/agents/role-child.ts:76` · constant · ×1 files · ×2 uses

```ts
export const RATE_LIMIT_RETRIES
```

Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all.

<a id="interface-attachAsCreated"></a>

**`attachAsCreated`** · `packages/agent-factory/src/agents/role-child.ts:508-516` · function · ×1 files · ×1 uses

```ts
export async function attachAsCreated(engine: Engine, thread: SessionId, hooks: RunHooks): Promise<void>
```

Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good.

<a id="interface-endLeftRun"></a>

**`endLeftRun`** · `packages/agent-factory/src/agents/role-child.ts:485-489` · function · ×1 files · ×1 uses

```ts
export async function endLeftRun(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts.

<a id="interface-rateLimitError"></a>

**`rateLimitError`** · `packages/agent-factory/src/agents/role-child.ts:143-146` · function · ×1 files · ×1 uses

```ts
export function rateLimitError(events: readonly PiEvent[]): string | null
```

The provider's rate-limit error that ended the child's run, null when its run did not end on one.

<a id="interface-rateLimitWaitMs"></a>

**`rateLimitWaitMs`** · `packages/agent-factory/src/agents/role-child.ts:149` · constant · ×1 files · ×1 uses

```ts
export const rateLimitWaitMs
```

The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first.

<a id="interface-recordingEngine"></a>

**`recordingEngine`** · `packages/agent-factory/src/agents/role-child.ts:590-603` · function · ×1 files · ×1 uses

```ts
export function recordingEngine(engine: Engine): Engine
```

`engine`, naming each session it creates in the lasting record of factory agent threads before anything is sent to it.

<a id="interface-recordingToolServer"></a>

**`recordingToolServer`** · `packages/agent-factory/src/agents/role-child.ts:562-587` · function · ×1 files · ×1 uses

```ts
export async function recordingToolServer(grant: { role: string; tools: readonly string[] }, record: ThreadRecord): Promise<{ server: ToolServer; revokeUnsettled(): Promise<void> }>
```

The tool server's `factory` server for one thread start, recording the new thread as its grant is bound, before
the first run. It issues `grant` whatever the places asked of it: the factory's tools are its own.
`revokeUnsettled`: after a failed start, revokes the grant unless it was bound or revoked: the machine-wide tool
server would keep it for the life of its process (runRole revokes its own failures).

<a id="interface-takeBackPending"></a>

**`takeBackPending`** · `packages/agent-factory/src/agents/role-child.ts:492-505` · function · ×1 files · ×1 uses

```ts
export async function takeBackPending(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn; answers their texts.

<a id="interface-waitUnlessCancelled"></a>

**`waitUnlessCancelled`** · `packages/agent-factory/src/agents/role-child.ts:152-159` · function · ×1 files · ×1 uses

```ts
export async function waitUnlessCancelled(ms: number, cancelled: () => boolean): Promise<boolean>
```

Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end.

<a id="interface-RoleSlotRequest"></a>

**`RoleSlotRequest`** · `packages/agent-factory/src/agents/role-child.ts:179-191` · interface · ×0 files · ×0 uses

```ts
export interface RoleSlotRequest
```
