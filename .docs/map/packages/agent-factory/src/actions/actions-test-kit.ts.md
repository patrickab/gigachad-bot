# `packages/agent-factory/src/actions/actions-test-kit.ts`

Test helpers that start and read tasks and waves through actions, or stand in for the process running a task

Tests that run factory actions start their tasks and waves here, apart from the task fixtures, so that tests of lower layers do not load the actions. Tests that check only what an action records, answers or sends use the stub, with which a started task becomes `blocked` at once and no real agent starts.

Consumes:
- The public actions through `core.ts`, called as a client would
- The case directory and ready-made repositories of task/core-test-kit.ts
- The order of a task runner's arguments: task id, session directory and session id right after the script, the command last

Provides:
- A registered repository, a started task and its record, a started wave and its view
- A stub that leaves the task's session file with a `blocked` state and releases the runner's lock
- The task id and command of each start the stub received
- A stand-in for the plugin's call of the factory CLI that runs the action in the test process, parameters and result copied through JSON as the child would

Invariants:
- A test file using the stub registers `afterEach(() => mock.restore())`: the stub is process-wide and otherwise reaches the test files after it

Facts:
- A task whose session file does not exist yet gets a made-up one; an existing file only gets the state appended
- The stand-in lies here and not in src/pi, whose non-test modules may not reach the action table

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCall`](#interface-FactoryCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:19` |
| [`callInProcess`](#interface-callInProcess) | constant | ×0 | ×0 | `factoryCall` on this process's core, its params and result JSON as through the child. | `packages/agent-factory/src/actions/actions-test-kit.ts:22` |
| [`getWave`](#interface-getWave) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:39` |
| [`registeredRepo`](#interface-registeredRepo) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:28-32` |
| [`sentCommands`](#interface-sentCommands) | constant | ×0 | ×0 | Each command sent through a new runner: the task's id and the command. | `packages/agent-factory/src/actions/actions-test-kit.ts:53` |
| [`startTask`](#interface-startTask) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:24-26` |
| [`startWave`](#interface-startWave) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:34-37` |
| [`stubTaskRunners`](#interface-stubTaskRunners) | function | ×0 | ×0 | Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process. | `packages/agent-factory/src/actions/actions-test-kit.ts:42-50` |

<a id="interface-FactoryCall"></a>

**`FactoryCall`** · `packages/agent-factory/src/actions/actions-test-kit.ts:19` · type · ×0 files · ×0 uses

```ts
export type FactoryCall
```

<a id="interface-callInProcess"></a>

**`callInProcess`** · `packages/agent-factory/src/actions/actions-test-kit.ts:22` · constant · ×0 files · ×0 uses

```ts
export const callInProcess
```

`factoryCall` on this process's core, its params and result JSON as through the child.

<a id="interface-getWave"></a>

**`getWave`** · `packages/agent-factory/src/actions/actions-test-kit.ts:39` · constant · ×0 files · ×0 uses

```ts
export const getWave
```

<a id="interface-registeredRepo"></a>

**`registeredRepo`** · `packages/agent-factory/src/actions/actions-test-kit.ts:28-32` · function · ×0 files · ×0 uses

```ts
export async function registeredRepo(withConfig = true): Promise<string>
```

<a id="interface-sentCommands"></a>

**`sentCommands`** · `packages/agent-factory/src/actions/actions-test-kit.ts:53` · constant · ×0 files · ×0 uses

```ts
export const sentCommands
```

Each command sent through a new runner: the task's id and the command.

<a id="interface-startTask"></a>

**`startTask`** · `packages/agent-factory/src/actions/actions-test-kit.ts:24-26` · function · ×0 files · ×0 uses

```ts
export async function startTask(repo: string, title = "feat: add b"): Promise<TaskRecord>
```

<a id="interface-startWave"></a>

**`startWave`** · `packages/agent-factory/src/actions/actions-test-kit.ts:34-37` · function · ×0 files · ×0 uses

```ts
export async function startWave(repo: string, tasks: unknown, extra: Record<string, unknown> = {}): Promise<WaveView>
```

<a id="interface-stubTaskRunners"></a>

**`stubTaskRunners`** · `packages/agent-factory/src/actions/actions-test-kit.ts:42-50` · function · ×0 files · ×0 uses

```ts
export function stubTaskRunners(): Mock<typeof lock.startRunner>
```

Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process.
