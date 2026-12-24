# `packages/agent-factory/src/workspace/runner-test-kit.ts`

Test helper that runs the factory's background processes inside the test process, so tests need not boot them.

Booting a detached runner (the background process behind a landing, a review or a wave) costs up to a second of CPU, far more than its work. With this kit a test gets that work done for real in its own process, except for a task's agent run, which is only imitated. Tests that need a runner merely to exist use the stand-in kit in the wave directory.

Consumes:
- The factory starting its background work through the shared runner-start and detached-spawn functions, which the kit replaces per test
- `FAKE_PI_LOG`, the log of the tests' fake `pi`, to which a stand-in task run adds its prompt
- `FAKE_PI_START_END`: the state a started task ends in, `blocked` when unset

Provides:
- Real work of a workspace's landing (its full run included) and review, a wave's run and the sync after a target moved
- A stand-in task run that writes the session entries and states the fake `pi` would give, then pokes its wave unless that ended
- A way to wait until the runners started in the test process ended
- A switch to the real detached processes for the rest of one test, for tests about a process's death or handover

Invariants:
- The kit is registered before the test file's fixture, so its runners end before the fixture restores the environment

State:
- The set of runners in progress lives in the test process; replaced functions are restored after each test

Facts:
- The runner lock never finds a runner in the test process: wait with the kit's `ended`, not on the live wave runners, and never stop one
- Two waves run beside each other only while neither reviews nor merges, because that state belongs to the process
- An error of a runner in the test process is only printed, it does not fail the test by itself
- After each test a wave still running is ended by deleting its directory and poking it; runners not done within 20 seconds fail the test
- A stand-in task run throws when `FAKE_PI_HOLD` or `FAKE_PI_SCRIPT` is set: such a test needs the real processes
- After a rejected review the stand-in task rests `blocked`, not `reviewing`, since it fixes nothing
- A runner the kit does not know, such as a gate proof, starts as a real process
- The wave runner is imported only when a test starts a wave, because it loads the whole factory

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InProcessRunners`](#interface-InProcessRunners) | interface | ×0 | ×0 |  | `packages/agent-factory/src/workspace/runner-test-kit.ts:51-56` |
| [`useInProcessRunners`](#interface-useInProcessRunners) | function | ×0 | ×0 | Registers the hooks; call it BEFORE the file's fixture: its runners end before the fixture restores the environment. | `packages/agent-factory/src/workspace/runner-test-kit.ts:59-116` |

<a id="interface-InProcessRunners"></a>

**`InProcessRunners`** · `packages/agent-factory/src/workspace/runner-test-kit.ts:51-56` · interface · ×0 files · ×0 uses

```ts
export interface InProcessRunners
```

<a id="interface-useInProcessRunners"></a>

**`useInProcessRunners`** · `packages/agent-factory/src/workspace/runner-test-kit.ts:59-116` · function · ×0 files · ×0 uses

```ts
export function useInProcessRunners(): InProcessRunners
```

Registers the hooks; call it BEFORE the file's fixture: its runners end before the fixture restores the environment.
