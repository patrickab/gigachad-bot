# `packages/agent-factory/src/agents/role-child.ts`

Runs the factory's read-only agents, such as reviewers and scouts, as threads of the agent engine.

These agents (reviewer, orchestrator, architect, scout) read a checkout but must never change it. A run leases a working folder, starts the agent as a thread of the agent engine, collects its events and undoes the changes it made to files git does not ignore. It also takes the agent's result: a hand-over by a contract (a typed result the agent submits with a tool), else plain text.

Consumes:
- The pool of reading folders: a bare checkout at a detached commit, nothing installed, never a coder's pi-slot
- The agent engine, which every run is a thread of
- The session's recorded threads
- The role's definition as `thread-agent.ts` loads it, its composed context and its read decision
- The thread follower of `thread-transcript.ts` for a thread run's live events and run facts
- The thread measurement of `pool/agent-usage.ts` for what a thread's process used
- The hand-over store of `hand-over.ts`; the receiver's check runs in the contract's tool, not here
- From the caller, optionally a hand-over contract with its effect (`handOver`), a step hook (`afterStep`) and factory tools of the role to withhold
- `thread-launch.ts` for starting a new thread (with its wait for a newer engine service), taking over one a dead launcher left and the launch's records
- `rate-limit-wait.ts` for whether and until when to wait after a rate limit, for noting that wait in the session folder, and for the message a rerun sends

Provides:
- One run of a read-only role with automatic reruns after the provider's rate limit; with `skipsResetWait` a used-up subscription limit ends the run instead of waiting for its reset
- A rerun into a thread that holds the message sends only the short continue message and records that as the launch's message; one that starts a new thread sends the whole prompt
- For a run with a contract: the accepted, missing or refused hand-over; what the caller's effect refuses goes back to the thread up to the refusal limit, and a required one missing is asked for once
- For a plan agent's run (architect): the handed-over value, or a thrown failure saying why there is none: no reading folder, a run that did not settle, a changed folder, a missing or refused hand-over
- Ending the thread an earlier call left, also for a caller whose launcher died (`stopEarlierThread`)
- A `hand_over` run fact for a launch with a contract, unless the run is void, cancelled or failed for another reason
- An end that reads `failed` with the provider's message when the turn ended on a provider error
- An end that reads `failed` with the reason when the engine cannot be reached, so callers block as for a refused start
- An end that reads `failed`, with nothing recorded, when the role's definition is faulty; a fault that composing the first message already meets throws from the caller's compose first
- A new thread on an engine service too old to start it waits, without a time limit, for a newer one and says so in the caller's log; a cancel meanwhile ends the run `cancelled`, without a thread
- The folder put back when the agent changed it, with the changed paths reported so callers can void the run; a changed file that git ignores is neither noticed nor put back
- The lease of a reading folder around a run, released whatever happens; a session gets its last folder back while it is free
- The recorded wait for that folder, with the reading folders then in use and their cap

Invariants:
- The folder must be at a detached checkout: with a branch checked out, a merge during the run would look like the agent's edit
- The agent launch is recorded before the agent starts, reruns included; a run refused for an unreachable engine records none
- A resumed session keeps the system prompt file written when it started; only a missing file is written again
- A new thread's first message is the prompt alone, and no place file applies to it
- Every thread record written here names the release that launched the run
- A resumed thread has its pending messages taken back and its running turn interrupted, then gets its run hooks attached, is followed and is measured before the turn is sent
- Scout, reviewer and architect calls each start their own thread and revoke it afterwards; the orchestrator keeps its thread
- The hand-over turn is opened once per call, rate-limit reruns included, and only after a left turn ended: an earlier call's thread is revoked first when a hand-over is expected
- A cancelled run, or one that changed its folder, applies no hand-over
- An engine error during a turn ends the run as failed instead of throwing, so the folder is still compared and put back; a turn that broke off after an accepted hand-over counts as settled

State:
- `system-prompt.md` in the session folder
- The wait for a leased folder, held in memory keyed by the slot object and reported with the first run in that lease only

Facts:
- The thread to resume is looked up once per run, before the launch is recorded, so the message sent fits the thread that gets it
- A run that waits for a newer engine service or for a rate limit keeps its reading folder leased meanwhile
- A rate-limit wait ended by a cancel makes the run answer null, and its noted wait is forgotten
- A settled run with a contract is not rerun, even when its events show a rate limit
- A run that is to hand over ends `failed` when its thread lacks the contract's tool: a role must name the contract among its factory tools, and a resumed thread must have been started with it
- A thread created without `afterStep` gets its hooks attached without it, since whether a session has that hook is fixed for good
- A refusal is a `FactoryError` thrown by the effect; other errors propagate
- Runs have no time limit: only a cancel ends one early
- A run can end with its hand-over missing or refused, so callers must handle both

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](hand-over.ts.md)
- [`packages/agent-factory/src/agents/rate-limit-wait.ts`](rate-limit-wait.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](../pool/reading-folders.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`composedPrompt`](#interface-composedPrompt) | constant | ×5 | ×5 |  | `packages/agent-factory/src/agents/role-child.ts:283` |
| [`withRoleSlot`](#interface-withRoleSlot) | function | ×5 | ×5 | Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued. `run`… | `packages/agent-factory/src/agents/role-child.ts:205-220` |
| [`ComposedPrompt`](#interface-ComposedPrompt) | type | ×4 | ×6 | A composed message and its volatile parts, to record with the launch. | `packages/agent-factory/src/agents/role-child.ts:281` |
| [`runRoleChild`](#interface-runRoleChild) | function | ×4 | ×4 | A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early. | `packages/agent-factory/src/agents/role-child.ts:228-246` |
| [`RoleRun`](#interface-RoleRun) | interface | ×3 | ×7 | A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).… | `packages/agent-factory/src/agents/role-child.ts:146-153` |
| [`RoleLaunch`](#interface-RoleLaunch) | interface | ×2 | ×3 | A read-only role child in a reading folder it may read, not change. | `packages/agent-factory/src/agents/role-child.ts:101-139` |
| [`RoleHandOver`](#interface-RoleHandOver) | type | ×1 | ×1 | What a run hands over. `apply` takes an accepted value once per id and refuses by throwing a `FactoryError`, which the… | `packages/agent-factory/src/agents/role-child.ts:98` |
| [`handedOver`](#interface-handedOver) | function | ×1 | ×1 | What a plan agent's run handed over; throws why there is nothing. | `packages/agent-factory/src/agents/role-child.ts:156-164` |
| [`stopEarlierThread`](#interface-stopEarlierThread) | function | ×1 | ×1 | Ends for good the thread of an earlier call, whose launcher may have died while it ran. | `packages/agent-factory/src/agents/role-child.ts:477-481` |
| [`RoleSlotRequest`](#interface-RoleSlotRequest) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/role-child.ts:181-193` |

<a id="interface-composedPrompt"></a>

**`composedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:283` · constant · ×5 files · ×5 uses

```ts
export const composedPrompt
```

<a id="interface-withRoleSlot"></a>

**`withRoleSlot`** · `packages/agent-factory/src/agents/role-child.ts:205-220` · function · ×5 files · ×5 uses

```ts
export async function withRoleSlot<T>(request: RoleSlotRequest, run: (slot: PiSlot, folder: string) => Promise<T>): Promise<T | null>
```

Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued.
`run` gets the folder its prompts name and read: the request's session folder, else the leased one.

<a id="interface-ComposedPrompt"></a>

**`ComposedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:281` · type · ×4 files · ×6 uses

```ts
export type ComposedPrompt
```

A composed message and its volatile parts, to record with the launch.

<a id="interface-runRoleChild"></a>

**`runRoleChild`** · `packages/agent-factory/src/agents/role-child.ts:228-246` · function · ×4 files · ×4 uses

```ts
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null>
```

A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early.
- A run that ends on a rate limit runs again in the same session and slot after a wait (`rateLimitWait`); once its
  retries are used up, or for a used-up limit with `skipsResetWait`, the last run is answered as it is
- Null: cancelled between runs

<a id="interface-RoleRun"></a>

**`RoleRun`** · `packages/agent-factory/src/agents/role-child.ts:146-153` · interface · ×3 files · ×7 uses

```ts
export interface RoleRun
```

A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
`isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
`handOver`: what a launch with `handOver` got; `missing` too for a cancelled run or one that changed its folder.

<a id="interface-RoleLaunch"></a>

**`RoleLaunch`** · `packages/agent-factory/src/agents/role-child.ts:101-139` · interface · ×2 files · ×3 uses

```ts
export interface RoleLaunch
```

A read-only role child in a reading folder it may read, not change.

<a id="interface-RoleHandOver"></a>

**`RoleHandOver`** · `packages/agent-factory/src/agents/role-child.ts:98` · type · ×1 files · ×1 uses

```ts
export type RoleHandOver
```

What a run hands over. `apply` takes an accepted value once per id and refuses by throwing a `FactoryError`, which the
thread is told; a dead process's hand-over is read with `readHandOver` before launching again. The
receiver's check is the tool's (`HAND_OVER_CHECKS`).

<a id="interface-handedOver"></a>

**`handedOver`** · `packages/agent-factory/src/agents/role-child.ts:156-164` · function · ×1 files · ×1 uses

```ts
export function handedOver<T>(role: ReadOnlyRole, run: RoleRun | null, contract: AgentContract<T>): T
```

What a plan agent's run handed over; throws why there is nothing.

<a id="interface-stopEarlierThread"></a>

**`stopEarlierThread`** · `packages/agent-factory/src/agents/role-child.ts:477-481` · function · ×1 files · ×1 uses

```ts
export async function stopEarlierThread(engine: Engine, thread: SessionId): Promise<void>
```

Ends for good the thread of an earlier call, whose launcher may have died while it ran.

<a id="interface-RoleSlotRequest"></a>

**`RoleSlotRequest`** · `packages/agent-factory/src/agents/role-child.ts:181-193` · interface · ×0 files · ×0 uses

```ts
export interface RoleSlotRequest
```
