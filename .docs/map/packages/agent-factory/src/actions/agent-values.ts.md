# `packages/agent-factory/src/actions/agent-values.ts`

The values an agent's tools and hooks read: from the file `ASSIGNMENT_ENV` names, which for an engine thread's tool…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](../pi/register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentChildEnv`](#interface-agentChildEnv) | function | ×5 | ×7 | The environment of a child process an extension starts: the pi's own, its agent values from the assignment. | `packages/agent-factory/src/actions/agent-values.ts:110-114` |
| [`agentValue`](#interface-agentValue) | function | ×3 | ×19 |  | `packages/agent-factory/src/actions/agent-values.ts:78-82` |
| [`ASSIGNMENT_ENV`](../base/thread-record.ts.md#interface-ASSIGNMENT_ENV) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/thread-record.ts | `packages/agent-factory/src/actions/agent-values.ts:20` |
| [`REVIEW_PLAN_ENV`](#interface-REVIEW_PLAN_ENV) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/agent-values.ts:25` |
| [`REVIEW_TASK_ENV`](#interface-REVIEW_TASK_ENV) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/agent-values.ts:24` |
| [`REVIEW_WAVE_ENV`](#interface-REVIEW_WAVE_ENV) | constant | ×1 | ×1 | A wave reviewer's wave, task and plan store. | `packages/agent-factory/src/actions/agent-values.ts:23` |
| [`agentValues`](#interface-agentValues) | function | ×1 | ×1 | Every current value, for the environment of a child process. | `packages/agent-factory/src/actions/agent-values.ts:90-94` |
| [`borrowOwner`](#interface-borrowOwner) | function | ×1 | ×1 | Whom the calling reading agent works for, from its agent values; refused for any other caller. | `packages/agent-factory/src/actions/agent-values.ts:97-107` |
| [`isScoutPi`](#interface-isScoutPi) | function | ×1 | ×1 | Whether this pi runs a scout: a scout starts no scout. | `packages/agent-factory/src/actions/agent-values.ts:85-87` |
| [`AGENT_VALUE_NAMES`](#interface-AGENT_VALUE_NAMES) | constant | ×0 | ×0 | Every variable name an agent's tools or hooks read as an agent value. | `packages/agent-factory/src/actions/agent-values.ts:28-54` |

<a id="interface-agentChildEnv"></a>

**`agentChildEnv`** · `packages/agent-factory/src/actions/agent-values.ts:110-114` · function · ×5 files · ×7 uses

```ts
export function agentChildEnv(): Record<string, string | undefined>
```

The environment of a child process an extension starts: the pi's own, its agent values from the assignment.

<a id="interface-agentValue"></a>

**`agentValue`** · `packages/agent-factory/src/actions/agent-values.ts:78-82` · function · ×3 files · ×19 uses

```ts
export function agentValue(name: string): string | undefined
```

<a id="interface-ASSIGNMENT_ENV"></a>

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/actions/agent-values.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md#interface-ASSIGNMENT_ENV)

<a id="interface-REVIEW_PLAN_ENV"></a>

**`REVIEW_PLAN_ENV`** · `packages/agent-factory/src/actions/agent-values.ts:25` · constant · ×1 files · ×1 uses

```ts
export const REVIEW_PLAN_ENV
```

<a id="interface-REVIEW_TASK_ENV"></a>

**`REVIEW_TASK_ENV`** · `packages/agent-factory/src/actions/agent-values.ts:24` · constant · ×1 files · ×1 uses

```ts
export const REVIEW_TASK_ENV
```

<a id="interface-REVIEW_WAVE_ENV"></a>

**`REVIEW_WAVE_ENV`** · `packages/agent-factory/src/actions/agent-values.ts:23` · constant · ×1 files · ×1 uses

```ts
export const REVIEW_WAVE_ENV
```

A wave reviewer's wave, task and plan store.

<a id="interface-agentValues"></a>

**`agentValues`** · `packages/agent-factory/src/actions/agent-values.ts:90-94` · function · ×1 files · ×1 uses

```ts
export function agentValues(): Record<string, string>
```

Every current value, for the environment of a child process.

<a id="interface-borrowOwner"></a>

**`borrowOwner`** · `packages/agent-factory/src/actions/agent-values.ts:97-107` · function · ×1 files · ×1 uses

```ts
export function borrowOwner(): SlotOwner
```

Whom the calling reading agent works for, from its agent values; refused for any other caller.

<a id="interface-isScoutPi"></a>

**`isScoutPi`** · `packages/agent-factory/src/actions/agent-values.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function isScoutPi(): boolean
```

Whether this pi runs a scout: a scout starts no scout.

<a id="interface-AGENT_VALUE_NAMES"></a>

**`AGENT_VALUE_NAMES`** · `packages/agent-factory/src/actions/agent-values.ts:28-54` · constant · ×0 files · ×0 uses

```ts
export const AGENT_VALUE_NAMES: readonly string[]
```

Every variable name an agent's tools or hooks read as an agent value.
