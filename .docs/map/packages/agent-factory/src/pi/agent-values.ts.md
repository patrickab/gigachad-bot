# `packages/agent-factory/src/pi/agent-values.ts`

Reads what the current factory agent is assigned to: its role, task, wave, plan and system prompt

A factory Pi process stays warm and serves one agent after another, so an agent's identity cannot live in the process environment. It lives in an assignment file that the process's host rewrites, and every tool and hook reads it through this module at the moment it needs a value. A user's own Pi session has no such file and therefore no agent values.

Consumes:
- The JSON assignment file named by `FACTORY_PI_SLOT_ASSIGNMENT`; for a thread's tool call and shell commands, the thread record, which has the same shape

Provides:
- The current value of an agent variable, never one inherited from the process environment
- The environment for child processes: the process's own with every agent value replaced by the assignment's
- Whether this process is a factory Pi and whether it runs a scout
- Whom a reading agent works for (its scout, wave, workspace or plan), as the owner `factory borrow` leases a folder for; refused when no such value is set

Invariants:
- Values are read at each use, never cached: the host can switch the process to another agent between calls
- An environment variable read as an agent value must be in the list of agent value names, else a child process inherits a stale one from the environment

Facts:
- The name of the assignment variable is defined in `thread-shell.ts`, which a thread's Pi loads without this module's imports, and re-exported here
- A missing assignment file means no assignment, while an unreadable or malformed one throws
- A process counts as a factory Pi when the assignment variable is present, even while no agent is assigned

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/thread-shell.ts`](thread-shell.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](factory-agent.ts.md)
- [`packages/agent-factory/src/pi/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](../pool/pi-slot-host-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentChildEnv`](#interface-agentChildEnv) | function | ×5 | ×8 | The environment of a child process an extension starts: the pi's own, its agent values from the assignment. | `packages/agent-factory/src/pi/agent-values.ts:115-119` |
| [`agentValue`](#interface-agentValue) | function | ×4 | ×22 |  | `packages/agent-factory/src/pi/agent-values.ts:83-87` |
| [`isFactoryPi`](#interface-isFactoryPi) | function | ×4 | ×11 | A user's own Pi session is not a factory pi. | `packages/agent-factory/src/pi/agent-values.ts:134-136` |
| [`ASSIGNMENT_ENV`](thread-shell.ts.md#interface-ASSIGNMENT_ENV) | re-export | ×2 | ×2 | from packages/agent-factory/src/pi/thread-shell.ts | `packages/agent-factory/src/pi/agent-values.ts:21` |
| [`isScoutPi`](#interface-isScoutPi) | function | ×2 | ×2 | Whether this pi runs a scout: a scout starts no scout. | `packages/agent-factory/src/pi/agent-values.ts:90-92` |
| [`AGENT_VALUE_NAMES`](#interface-AGENT_VALUE_NAMES) | constant | ×1 | ×1 | Every variable name an agent's tools or hooks read as an agent value. | `packages/agent-factory/src/pi/agent-values.ts:29-55` |
| [`REVIEW_PLAN_ENV`](#interface-REVIEW_PLAN_ENV) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-values.ts:26` |
| [`REVIEW_TASK_ENV`](#interface-REVIEW_TASK_ENV) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-values.ts:25` |
| [`REVIEW_WAVE_ENV`](#interface-REVIEW_WAVE_ENV) | constant | ×1 | ×1 | A wave reviewer's wave, task and plan store (`reviewer-tool.ts`). | `packages/agent-factory/src/pi/agent-values.ts:24` |
| [`agentValues`](#interface-agentValues) | function | ×1 | ×1 | Every current value, for the environment of a child process. | `packages/agent-factory/src/pi/agent-values.ts:95-99` |
| [`assignmentStartedAt`](#interface-assignmentStartedAt) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-values.ts:127-131` |
| [`assignmentSystemPrompt`](#interface-assignmentSystemPrompt) | function | ×1 | ×1 | The assignment's system prompt; undefined outside a host's pi or while there is no assignment. | `packages/agent-factory/src/pi/agent-values.ts:122-125` |
| [`borrowOwner`](#interface-borrowOwner) | function | ×1 | ×1 | Whom the calling reading agent works for, from its agent values; refused for any other caller. | `packages/agent-factory/src/pi/agent-values.ts:102-112` |

<a id="interface-agentChildEnv"></a>

**`agentChildEnv`** · `packages/agent-factory/src/pi/agent-values.ts:115-119` · function · ×5 files · ×8 uses

```ts
export function agentChildEnv(): Record<string, string | undefined>
```

The environment of a child process an extension starts: the pi's own, its agent values from the assignment.

<a id="interface-agentValue"></a>

**`agentValue`** · `packages/agent-factory/src/pi/agent-values.ts:83-87` · function · ×4 files · ×22 uses

```ts
export function agentValue(name: string): string | undefined
```

<a id="interface-isFactoryPi"></a>

**`isFactoryPi`** · `packages/agent-factory/src/pi/agent-values.ts:134-136` · function · ×4 files · ×11 uses

```ts
export function isFactoryPi(): boolean
```

A user's own Pi session is not a factory pi.

<a id="interface-ASSIGNMENT_ENV"></a>

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/pi/agent-values.ts:21` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/pi/thread-shell.ts`](thread-shell.ts.md#interface-ASSIGNMENT_ENV)

<a id="interface-isScoutPi"></a>

**`isScoutPi`** · `packages/agent-factory/src/pi/agent-values.ts:90-92` · function · ×2 files · ×2 uses

```ts
export function isScoutPi(): boolean
```

Whether this pi runs a scout: a scout starts no scout.

<a id="interface-AGENT_VALUE_NAMES"></a>

**`AGENT_VALUE_NAMES`** · `packages/agent-factory/src/pi/agent-values.ts:29-55` · constant · ×1 files · ×1 uses

```ts
export const AGENT_VALUE_NAMES: readonly string[]
```

Every variable name an agent's tools or hooks read as an agent value.

<a id="interface-REVIEW_PLAN_ENV"></a>

**`REVIEW_PLAN_ENV`** · `packages/agent-factory/src/pi/agent-values.ts:26` · constant · ×1 files · ×1 uses

```ts
export const REVIEW_PLAN_ENV
```

<a id="interface-REVIEW_TASK_ENV"></a>

**`REVIEW_TASK_ENV`** · `packages/agent-factory/src/pi/agent-values.ts:25` · constant · ×1 files · ×1 uses

```ts
export const REVIEW_TASK_ENV
```

<a id="interface-REVIEW_WAVE_ENV"></a>

**`REVIEW_WAVE_ENV`** · `packages/agent-factory/src/pi/agent-values.ts:24` · constant · ×1 files · ×1 uses

```ts
export const REVIEW_WAVE_ENV
```

A wave reviewer's wave, task and plan store (`reviewer-tool.ts`).

<a id="interface-agentValues"></a>

**`agentValues`** · `packages/agent-factory/src/pi/agent-values.ts:95-99` · function · ×1 files · ×1 uses

```ts
export function agentValues(): Record<string, string>
```

Every current value, for the environment of a child process.

<a id="interface-assignmentStartedAt"></a>

**`assignmentStartedAt`** · `packages/agent-factory/src/pi/agent-values.ts:127-131` · function · ×1 files · ×1 uses

```ts
export function assignmentStartedAt(): number
```

<a id="interface-assignmentSystemPrompt"></a>

**`assignmentSystemPrompt`** · `packages/agent-factory/src/pi/agent-values.ts:122-125` · function · ×1 files · ×1 uses

```ts
export function assignmentSystemPrompt(): string | undefined
```

The assignment's system prompt; undefined outside a host's pi or while there is no assignment.

<a id="interface-borrowOwner"></a>

**`borrowOwner`** · `packages/agent-factory/src/pi/agent-values.ts:102-112` · function · ×1 files · ×1 uses

```ts
export function borrowOwner(): SlotOwner
```

Whom the calling reading agent works for, from its agent values; refused for any other caller.
