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

Invariants:
- A test file using the stub registers `afterEach(() => mock.restore())`: the stub is process-wide and otherwise reaches the test files after it

Facts:
- A task whose session file does not exist yet gets a made-up one; an existing file only gets the state appended

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`getWave`](#interface-getWave) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:32` |
| [`registeredRepo`](#interface-registeredRepo) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:21-25` |
| [`sentCommands`](#interface-sentCommands) | constant | ×0 | ×0 | Each command sent through a new runner: the task's id and the command. | `packages/agent-factory/src/actions/actions-test-kit.ts:46` |
| [`startTask`](#interface-startTask) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:17-19` |
| [`startWave`](#interface-startWave) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-test-kit.ts:27-30` |
| [`stubTaskRunners`](#interface-stubTaskRunners) | function | ×0 | ×0 | Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process. | `packages/agent-factory/src/actions/actions-test-kit.ts:35-43` |

<a id="interface-getWave"></a>

**`getWave`** · `packages/agent-factory/src/actions/actions-test-kit.ts:32` · constant · ×0 files · ×0 uses

```ts
export const getWave
```

<a id="interface-registeredRepo"></a>

**`registeredRepo`** · `packages/agent-factory/src/actions/actions-test-kit.ts:21-25` · function · ×0 files · ×0 uses

```ts
export async function registeredRepo(withConfig = true): Promise<string>
```

<a id="interface-sentCommands"></a>

**`sentCommands`** · `packages/agent-factory/src/actions/actions-test-kit.ts:46` · constant · ×0 files · ×0 uses

```ts
export const sentCommands
```

Each command sent through a new runner: the task's id and the command.

<a id="interface-startTask"></a>

**`startTask`** · `packages/agent-factory/src/actions/actions-test-kit.ts:17-19` · function · ×0 files · ×0 uses

```ts
export async function startTask(repo: string, title = "feat: add b"): Promise<TaskRecord>
```

<a id="interface-startWave"></a>

**`startWave`** · `packages/agent-factory/src/actions/actions-test-kit.ts:27-30` · function · ×0 files · ×0 uses

```ts
export async function startWave(repo: string, tasks: unknown, extra: Record<string, unknown> = {}): Promise<WaveView>
```

<a id="interface-stubTaskRunners"></a>

**`stubTaskRunners`** · `packages/agent-factory/src/actions/actions-test-kit.ts:35-43` · function · ×0 files · ×0 uses

```ts
export function stubTaskRunners(): Mock<typeof lock.startRunner>
```

Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process.
