# `packages/agent-factory/src/scenarios/scenario-kit.ts`

Test kit that runs the whole factory end to end in a temporary folder, with the language model faked.

Scenario tests use real git, the real background runners and the real Pi with the factory plugin; a local server plays the model and answers from the test's script. Each test gets its own home, repository and settings, and its task runners, wave runners and Pi hosts are stopped afterwards.

Consumes:
- A real `pi` on the user's PATH
- A script that answers each model request as coder or reviewer

Provides:
- A case with a registered repository, factory actions, waits bounded by the test's deadline, received notices and recorded model calls
- Ready replies for writing a file, running a command and giving a review verdict

Invariants:
- Waits end 15 s before the test's timeout, so the cleanup runs before the timeout cuts it off
- Scenarios wait only until the shared deadline, never for a shorter fixed time: files run in parallel, and one cold start of a runner and its `pi` passes 30 s on a busy machine
- Wave runners are stopped before task runners: they would start new tasks meanwhile
- The process environment is restored after each case; it is changed globally while a case runs, so scenarios of one file cannot run concurrently

State:
- A temporary directory per case holding home, agent settings, memory stores and repositories

Facts:
- `pi` is not taken from a version manager's shims, which choose by HOME, nor from `node_modules/.bin`, which holds the version the types are built against
- agent-worktree is taken off PATH, so worktrees are made with plain git
- A request counts as the reviewer's when the verdict tool is offered to it
- A request that ends on a tool result does not reach the script and is not recorded: it is answered `done` unless the setup says otherwise
- Every model tier is set to the fake model in the repository's factory.yaml, since the defaults cannot be reached offline

## Directory

- [`packages/agent-factory/src/scenarios/`](../scenarios.md)

## Imports

- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store-test-kit.ts`](../base/store-test-kit.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](../pi/notifier.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Case`](#interface-Case) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:43-59` |
| [`ModelCall`](#interface-ModelCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:31-37` |
| [`Reply`](#interface-Reply) | type | ×0 | ×0 | One assistant message: tool calls, or text that ends the turn. | `packages/agent-factory/src/scenarios/scenario-kit.ts:40` |
| [`Role`](#interface-Role) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:30` |
| [`Script`](#interface-Script) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:41` |
| [`Setup`](#interface-Setup) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:150-159` |
| [`ToolCall`](#interface-ToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:38` |
| [`bash`](#interface-bash) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:84` |
| [`events`](#interface-events) | constant | ×0 | ×0 | The events of `notices`: `&lt;task\|wave>:&lt;id>:&lt;event>`, each key without its count. | `packages/agent-factory/src/scenarios/scenario-kit.ts:133` |
| [`scenario`](#interface-scenario) | function | ×0 | ×0 | A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,… | `packages/agent-factory/src/scenarios/scenario-kit.ts:165-241` |
| [`terminate`](#interface-terminate) | function | ×0 | ×0 | SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it. | `packages/agent-factory/src/scenarios/scenario-kit.ts:136-141` |
| [`verdict`](#interface-verdict) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:85-87` |
| [`write`](#interface-write) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:83` |
| [`writesNamed`](#interface-writesNamed) | constant | ×0 | ×0 | The coder writes the file its request names (`WRITE &lt;path>`); the reviewer approves. | `packages/agent-factory/src/scenarios/scenario-kit.ts:90-94` |

<a id="interface-Case"></a>

**`Case`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:43-59` · interface · ×0 files · ×0 uses

```ts
export interface Case
```

<a id="interface-ModelCall"></a>

**`ModelCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:31-37` · interface · ×0 files · ×0 uses

```ts
export interface ModelCall
```

<a id="interface-Reply"></a>

**`Reply`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:40` · type · ×0 files · ×0 uses

```ts
export type Reply
```

One assistant message: tool calls, or text that ends the turn.

<a id="interface-Role"></a>

**`Role`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:30` · type · ×0 files · ×0 uses

```ts
export type Role
```

<a id="interface-Script"></a>

**`Script`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:41` · type · ×0 files · ×0 uses

```ts
export type Script
```

<a id="interface-Setup"></a>

**`Setup`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:150-159` · interface · ×0 files · ×0 uses

```ts
export interface Setup
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:38` · type · ×0 files · ×0 uses

```ts
export type ToolCall
```

<a id="interface-bash"></a>

**`bash`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:84` · constant · ×0 files · ×0 uses

```ts
export const bash
```

<a id="interface-events"></a>

**`events`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:133` · constant · ×0 files · ×0 uses

```ts
export const events
```

The events of `notices`: `<task|wave>:<id>:<event>`, each key without its count.

<a id="interface-scenario"></a>

**`scenario`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:165-241` · function · ×0 files · ×0 uses

```ts
export function scenario(name: string, script: Script, body: (c: Case) => Promise<void>, setup: Setup = {}): void
```

A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,
`SCENARIO_TIMEOUT_MS` less `CLEANUP_MARGIN_MS` after its start, so the cleanup runs before the test's timeout cuts it off.

<a id="interface-terminate"></a>

**`terminate`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:136-141` · function · ×0 files · ×0 uses

```ts
export async function terminate(id: string): Promise<void>
```

SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it.

<a id="interface-verdict"></a>

**`verdict`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:85-87` · constant · ×0 files · ×0 uses

```ts
export const verdict
```

<a id="interface-write"></a>

**`write`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:83` · constant · ×0 files · ×0 uses

```ts
export const write
```

<a id="interface-writesNamed"></a>

**`writesNamed`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:90-94` · constant · ×0 files · ×0 uses

```ts
export const writesNamed: Script
```

The coder writes the file its request names (`WRITE <path>`); the reviewer approves.
