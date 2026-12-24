# `packages/agent-factory/src/actions/actions-test-kit.ts`

Test helper that replaces the process running a factory task, so action tests start no real agent

Tests of an action often check only what it records, answers or sends. With this stub a started task becomes `blocked` at once, and the test can read which command each start was given.

Consumes:
- The order of a task runner's arguments: the task's id, its session directory and its session id come right after the script, the command comes last

Provides:
- A stub that leaves the task's session file with a `blocked` state and releases the runner's lock
- The task id and command of each start the stub received

Invariants:
- A test file using the stub registers `afterEach(() => mock.restore())`: the stub is process-wide and otherwise reaches the test files after it

Facts:
- A task whose session file does not exist yet gets a made-up one; an existing file only gets the state appended

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sentCommands`](#interface-sentCommands) | constant | ×0 | ×0 | Each command sent through a new runner: the task's id and the command. | `packages/agent-factory/src/actions/actions-test-kit.ts:25` |
| [`stubTaskRunners`](#interface-stubTaskRunners) | function | ×0 | ×0 | Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process. | `packages/agent-factory/src/actions/actions-test-kit.ts:14-22` |

<a id="interface-sentCommands"></a>

**`sentCommands`** · `packages/agent-factory/src/actions/actions-test-kit.ts:25` · constant · ×0 files · ×0 uses

```ts
export const sentCommands
```

Each command sent through a new runner: the task's id and the command.

<a id="interface-stubTaskRunners"></a>

**`stubTaskRunners`** · `packages/agent-factory/src/actions/actions-test-kit.ts:14-22` · function · ×0 files · ×0 uses

```ts
export function stubTaskRunners(): Mock<typeof lock.startRunner>
```

Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process.
