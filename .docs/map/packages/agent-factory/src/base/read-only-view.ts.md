# `packages/agent-factory/src/base/read-only-view.ts`

Lets the factory's own commands leave a session's read-only view of its workspace by running them as a user service.

Such a session runs sandboxed with its workspace mounted read-only, and every process it starts inherits that view; only what the systemd user manager starts as a service runs outside. The factory's command entries and its detached runner starts go through here, while commands an agent chooses never do.

Consumes:
- `/proc` uid map and mount table, to tell a sandboxed view
- The systemd user manager through `systemd-run` and `systemctl --user`

Provides:
- Rerunning the current command line outside the view, with the caller's stdin, stdout, signals and exit code
- Starting a detached runner outside the view with its output appended to a log, answering its pid

Invariants:
- A command an agent chooses never goes through here: the session stays read-only
- The environment is passed by variable name, never as values on a command line, and without the user manager's own variables
- It imports only node built-ins and the control group module, since the spawn module imports it

Facts:
- Containers also look like a view: a failed way out is an error only where a git repository is mounted read-only, else the command runs in place
- Variable names systemd refuses, such as exported bash functions, are left out
- A started line with the pid on stderr is how it knows the command ran; without it stderr holds systemd's reason
- A call's service ends itself once its caller is gone, because a killed caller forwards no signal
- A call runs as `oneshot`: another service type ended by SIGINT or SIGTERM counts as successful
- `KillMode=process` lets what the command started detached outlive it
- A runner start returns only once the process runs its command, since the lock check knows a runner by its command line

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
