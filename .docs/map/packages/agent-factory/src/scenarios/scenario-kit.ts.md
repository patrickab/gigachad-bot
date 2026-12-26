# `packages/agent-factory/src/scenarios/scenario-kit.ts`

Test kit that runs the whole factory end to end in a temporary folder, with the language model faked.

Scenario tests use real git, the real background runners and the real Pi with the factory plugin; a local server plays the model and answers from the test's script. A case runs its agents as threads of an engine and tool server of its own. Everything a case started is stopped afterwards.

Consumes:
- A real `pi` on the user's PATH
- A script that answers each model request as coder, reviewer or wave orchestrator

Provides:
- A case with a registered repository, factory actions, waits bounded by the test's deadline, received notices and recorded model calls
- Ready replies for writing a file, running a command, a coder's pausing question to its supervisor and a review verdict
- A script names tools as Pi does, and the kit translates them into what a thread is offered

Invariants:
- Waits end 45 s before the test's timeout, so the cleanup (runners, tool server, engine service) runs before the timeout cuts it off
- Scenarios wait only until the shared deadline, never for a shorter fixed time: files run in parallel, and one cold start of a runner and its `pi` passes 30 s on a busy machine
- Cleanup order: wave runners, task runners, the test process's engine connection, the tool server, the engine service
- The process environment is restored after each case; it is changed globally while a case runs, so scenarios of one file cannot run concurrently

State:
- A temporary directory per case holding home, agent settings, engine state, memory stores and repositories

Facts:
- A question to the supervisor reaches a case's notices twice: as the pool message and as the factory's own notice; `isPoolMessage` tells them apart
- The test process keeps one engine connection, so it is closed after each case; else the next case would talk to a stopped engine
- A thread is offered the factory's tools as `mcp__factory__<name>` and no `submit_verdict`: a scripted call of it is answered as the JSON text of the thread's handoff
- A request counts as the reviewer's when the verdict tool or `read_diff` is offered to it, as the orchestrator's when `contract_write` is, else as the coder's
- An orchestrating turn's prompt only names its brief file, and the turn has to end on JSON of the schema in its prompt, which differs for a later relay turn: the script reads the brief and answers both itself
- The fake model is declared as reasoning, since the scenarios' tiers ask for a thinking level
- `pi` is not taken from a version manager's shims, which choose by HOME, nor from `node_modules/.bin`, which holds the version the types are built against; loading the kit throws when no other `pi` is on PATH
- agent-worktree is taken off PATH, so worktrees are made with plain git
- A request that ends on a tool result does not reach the script and is not recorded: it is answered `done` unless the setup says otherwise
- Every model tier is set to the fake model in the repository's factory.yaml, since the defaults cannot be reached offline

## Directory

- [`packages/agent-factory/src/scenarios/`](../scenarios.md)

## Imports

- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/store-test-kit.ts`](../base/store-test-kit.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../../harness-bridge/src/pi/client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Case`](#interface-Case) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:52-68` |
| [`ModelCall`](#interface-ModelCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:40-46` |
| [`Reply`](#interface-Reply) | type | ×0 | ×0 | One assistant message: tool calls, or text that ends the turn. | `packages/agent-factory/src/scenarios/scenario-kit.ts:49` |
| [`Role`](#interface-Role) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:39` |
| [`Script`](#interface-Script) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:50` |
| [`Setup`](#interface-Setup) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:199-208` |
| [`ToolCall`](#interface-ToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:47` |
| [`askSupervisor`](#interface-askSupervisor) | constant | ×0 | ×0 | A question of a coder in no orchestrated wave to its supervisor that pauses the task. | `packages/agent-factory/src/scenarios/scenario-kit.ts:104` |
| [`bash`](#interface-bash) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:102` |
| [`events`](#interface-events) | constant | ×0 | ×0 | The events of `notices`: `&lt;task\|wave>:&lt;id>:&lt;event>`, each key without its count. | `packages/agent-factory/src/scenarios/scenario-kit.ts:172` |
| [`isPoolMessage`](#interface-isPoolMessage) | constant | ×0 | ×0 | Whether `notice` is a pool message; a question to the supervisor comes as one and as a notice of the factory. | `packages/agent-factory/src/scenarios/scenario-kit.ts:175` |
| [`scenario`](#interface-scenario) | function | ×0 | ×0 | A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,… | `packages/agent-factory/src/scenarios/scenario-kit.ts:214-298` |
| [`terminate`](#interface-terminate) | function | ×0 | ×0 | SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it. | `packages/agent-factory/src/scenarios/scenario-kit.ts:178-183` |
| [`verdict`](#interface-verdict) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:105-107` |
| [`write`](#interface-write) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:101` |
| [`writesNamed`](#interface-writesNamed) | constant | ×0 | ×0 | The coder writes the file its request names (`WRITE &lt;path>`); the reviewer approves. | `packages/agent-factory/src/scenarios/scenario-kit.ts:110-114` |

<a id="interface-Case"></a>

**`Case`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:52-68` · interface · ×0 files · ×0 uses

```ts
export interface Case
```

<a id="interface-ModelCall"></a>

**`ModelCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:40-46` · interface · ×0 files · ×0 uses

```ts
export interface ModelCall
```

<a id="interface-Reply"></a>

**`Reply`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:49` · type · ×0 files · ×0 uses

```ts
export type Reply
```

One assistant message: tool calls, or text that ends the turn.

<a id="interface-Role"></a>

**`Role`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:39` · type · ×0 files · ×0 uses

```ts
export type Role
```

<a id="interface-Script"></a>

**`Script`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:50` · type · ×0 files · ×0 uses

```ts
export type Script
```

<a id="interface-Setup"></a>

**`Setup`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:199-208` · interface · ×0 files · ×0 uses

```ts
export interface Setup
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:47` · type · ×0 files · ×0 uses

```ts
export type ToolCall
```

<a id="interface-askSupervisor"></a>

**`askSupervisor`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:104` · constant · ×0 files · ×0 uses

```ts
export const askSupervisor
```

A question of a coder in no orchestrated wave to its supervisor that pauses the task.

<a id="interface-bash"></a>

**`bash`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:102` · constant · ×0 files · ×0 uses

```ts
export const bash
```

<a id="interface-events"></a>

**`events`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:172` · constant · ×0 files · ×0 uses

```ts
export const events
```

The events of `notices`: `<task|wave>:<id>:<event>`, each key without its count.

<a id="interface-isPoolMessage"></a>

**`isPoolMessage`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:175` · constant · ×0 files · ×0 uses

```ts
export const isPoolMessage
```

Whether `notice` is a pool message; a question to the supervisor comes as one and as a notice of the factory.

<a id="interface-scenario"></a>

**`scenario`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:214-298` · function · ×0 files · ×0 uses

```ts
export function scenario(name: string, script: Script, body: (c: Case) => Promise<void>, setup: Setup = {}): void
```

A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,
`SCENARIO_TIMEOUT_MS` less `CLEANUP_MARGIN_MS` after its start, so the cleanup runs before the test's timeout cuts it off.

<a id="interface-terminate"></a>

**`terminate`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:178-183` · function · ×0 files · ×0 uses

```ts
export async function terminate(id: string): Promise<void>
```

SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it.

<a id="interface-verdict"></a>

**`verdict`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:105-107` · constant · ×0 files · ×0 uses

```ts
export const verdict
```

<a id="interface-write"></a>

**`write`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:101` · constant · ×0 files · ×0 uses

```ts
export const write
```

<a id="interface-writesNamed"></a>

**`writesNamed`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:110-114` · constant · ×0 files · ×0 uses

```ts
export const writesNamed: Script
```

The coder writes the file its request names (`WRITE <path>`); the reviewer approves.
