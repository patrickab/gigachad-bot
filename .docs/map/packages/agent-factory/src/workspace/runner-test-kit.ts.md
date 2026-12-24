# `packages/agent-factory/src/workspace/runner-test-kit.ts`

Runs the detached runners a test starts inside the test process: booting one costs up to a second of CPU, far more than…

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
