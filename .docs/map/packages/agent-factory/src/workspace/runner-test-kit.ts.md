# `packages/agent-factory/src/workspace/runner-test-kit.ts`

Test helper that runs the factory's background processes inside the test process, so tests need not boot them.

Booting a detached runner (the background process behind a landing, a review, a wave, a plan's architect or a repository's planner) costs up to a second of CPU, far more than its work. With this kit a test gets that work done for real in its own process, except for a task's agent run, which is only imitated. Tests that need a runner merely to exist use the stand-in kit in the wave directory.

Consumes:
- The factory starting its background work through the shared runner-start and detached-spawn functions, which the kit replaces per test
- `FAKE_PI_LOG`, the tests' note log, to which a stand-in task run adds its prompt
- `FAKE_PI_START_END`: the state a started task ends in, `blocked` when unset

Provides:
- Real work of a workspace's landing (its full run included) and review, a wave's run, a plan's architect job, a repository's planner job, a gate proof and the sync after a target moved
- A stand-in task run that writes the session entries and states of the message, then pokes its wave unless that ended
- A way to wait until the runners started in the test process ended
- A switch to the real detached processes for the rest of one test, for tests about a process's stop, death or handover

Invariants:
- The kit is registered before the test file's fixture, so its runners end before the fixture restores the environment

State:
- The set of runners in progress lives in the test process; replaced functions are restored after each test

Facts:
- The runner lock never finds a runner in the test process: wait with the kit's `ended`, not on the live wave runners, and never stop one
- Two waves run beside each other only while neither reviews nor merges, because that state belongs to the process
- An error of a runner in the test process is only printed, it does not fail the test by itself
- After each test a wave still running is ended by deleting its directory and poking it, again every 200 ms, because a step in progress writes the directory anew; runners not done within 20 seconds fail the test
- After a rejected review the stand-in task rests `blocked`, not `reviewing`, since it fixes nothing
- A runner the kit does not know starts as a real process
- The wave runner, the architect job and the planner job are imported only when a test starts one
- A gate proof ends within milliseconds here: a test that looks at what happens while it runs holds its gate with a file

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](../wave/gates-prove-runner.ts.md)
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
| [`InProcessRunners`](#interface-InProcessRunners) | interface | ×0 | ×0 |  | `packages/agent-factory/src/workspace/runner-test-kit.ts:60-65` |
| [`useInProcessRunners`](#interface-useInProcessRunners) | function | ×0 | ×0 | Registers the hooks; call it BEFORE the file's fixture: its runners end before the fixture restores the environment. | `packages/agent-factory/src/workspace/runner-test-kit.ts:68-128` |

<a id="interface-InProcessRunners"></a>

**`InProcessRunners`** · `packages/agent-factory/src/workspace/runner-test-kit.ts:60-65` · interface · ×0 files · ×0 uses

```ts
export interface InProcessRunners
```

<a id="interface-useInProcessRunners"></a>

**`useInProcessRunners`** · `packages/agent-factory/src/workspace/runner-test-kit.ts:68-128` · function · ×0 files · ×0 uses

```ts
export function useInProcessRunners(): InProcessRunners
```

Registers the hooks; call it BEFORE the file's fixture: its runners end before the fixture restores the environment.
