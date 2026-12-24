# `packages/agent-factory/src/actions/actions-test-kit.ts`

What the tests of the actions share beside `core-test-kit.ts`: a stub of the task runners, for tests of what an action…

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
