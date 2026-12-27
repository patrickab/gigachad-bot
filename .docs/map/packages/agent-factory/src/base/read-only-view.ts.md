# `packages/agent-factory/src/base/read-only-view.ts`

The way out of a session's read-only view of its workspace, for the factory's own work.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)

## Imported by

- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runCallOutsideView`](#interface-runCallOutsideView) | function | ×2 | ×2 | Called by an entry before it does its work: in a read-only view, runs this process's own command line again outside and… | `packages/agent-factory/src/base/read-only-view.ts:185-214` |
| [`resemblesReadOnlyView`](#interface-resemblesReadOnlyView) | function | ×1 | ×1 | Whether this process lives in a user namespace of its own, as in a read-only view. | `packages/agent-factory/src/base/read-only-view.ts:52-58` |
| [`startRunnerOutsideView`](#interface-startRunnerOutsideView) | function | ×1 | ×1 | Starts a runner outside the view, its output appended to `logPath`, in the unit `unitOptions` describe. Answers its own… | `packages/agent-factory/src/base/read-only-view.ts:154-161` |

<a id="interface-runCallOutsideView"></a>

**`runCallOutsideView`** · `packages/agent-factory/src/base/read-only-view.ts:185-214` · function · ×2 files · ×2 uses

```ts
export async function runCallOutsideView(): Promise<number | null>
```

Called by an entry before it does its work: in a read-only view, runs this process's own command line again outside
and answers its exit code. Null: the caller does the work itself.
- stdin and stdout are the caller's own, stderr passes through; an abort reaches the process outside as the signal that
  came here, one that came before its start right after it
- In the process outside: watches for the end of its caller

<a id="interface-resemblesReadOnlyView"></a>

**`resemblesReadOnlyView`** · `packages/agent-factory/src/base/read-only-view.ts:52-58` · function · ×1 files · ×1 uses

```ts
export function resemblesReadOnlyView(): boolean
```

Whether this process lives in a user namespace of its own, as in a read-only view.

<a id="interface-startRunnerOutsideView"></a>

**`startRunnerOutsideView`** · `packages/agent-factory/src/base/read-only-view.ts:154-161` · function · ×1 files · ×1 uses

```ts
export async function startRunnerOutsideView(command: string[], env: Environment, logPath: string, cwd: string, unitOptions: string[]): Promise<number | null>
```

Starts a runner outside the view, its output appended to `logPath`, in the unit `unitOptions` describe. Answers its own
pid, which leads a process group; null as `startOutside`.
