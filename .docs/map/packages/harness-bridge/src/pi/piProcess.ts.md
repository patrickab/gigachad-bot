# `packages/harness-bridge/src/pi/piProcess.ts`

Runs one Pi process: sends it JSON commands, passes on its events, measures its resource use and shuts it down.

The Pi service starts one such process per live session, and one to list models. It speaks Pi's RPC mode, one JSON record per line on stdin and stdout. Where possible the process runs in a systemd scope of its own, so that the CPU, memory and tasks of one session and its tools can be told apart from the service and other sessions.

Consumes:
- A launch description: command, arguments, environment, folder and optionally the slice of its scope
- Pi's RPC mode, where a response repeats the id of its command
- `systemd-run` and the user's service manager for a scope per process, and that scope's cgroup v2 files for the figures
- `systemctl show` for the `KillMode` of the unit the starting process lies in

Provides:
- Requests that resolve with Pi's answer or reject with its error text or its exit
- A refused command rejects with an error class of its own (`PiRefusal`), which tells a caller that Pi did not carry it out; an exit rejects with a plain `Error`
- Every other record as an event, in the order Pi wrote them
- A close that waits for Pi's own exit and signals the whole process group only when Pi still runs after a second
- Resource figures of the process and everything it started that stays in its scope: null once it exited, each figure null when it cannot be read
- A scope in the launch's slice, else in the starter's, that ends with the starter's unit only where that unit ends its whole group
- Performance records of how long a session's process takes to run and then to answer its first command; the process that lists models records none
- `signalProcessGroup`, the one way to signal a process group, also for the lifecycle recovery

Invariants:
- Open requests are rejected only after stdout was drained or 500 ms passed since the exit, so a response written just before the exit still arrives
- `systemd-run --scope` execs the command, so the child's pid and process group stay the ones signalled
- Figures are read only from the group whose unit name this process was started in, never from the starter's group
- A stop or restart of the starter's unit ends the scope only where it ends the starter too

State:
- The child process, its open requests by id and the event listeners
- The starter's unit, slice, user manager group and whether scopes can be started are asked once per process, by the first launch
- The control groups of the scopes to kill when this process exits

Facts:
- A named slice replaces `--slice-inherit`; the kill at exit builds its control group path below the user manager's group by systemd's dash nesting (`a-b.slice` lies in `a.slice`)
- Without a scope a launch's slice is ignored and the process starts plainly
- A scope is used only when the starter lies under `user@<uid>.service`; else, or when `systemctl` or the `systemd-run` probe fails or the unit's `KillMode` is unknown, the process starts plainly and its figures are null
- `KillMode` `process` or `none`: the scope has no dependency on the unit; `control-group` or `mixed`: it is `BindsTo` the unit, which covers stop, kill and crash
- systemd passes no restart to a scope, so under a group-ending unit the starter also writes `cgroup.kill` on its scopes when it exits; a starter killed with SIGKILL during a restart leaves detached children
- No `After=` next to `BindsTo`: a scope started by a still-activating oneshot unit would hang
- Without `--expand-environment=no` `systemd-run` rewrites `$$` and `${NAME}` in Pi's arguments
- Resource limits set on the starter's unit itself do not cover the scope
- `processes` and `processesPeak` are the kernel's `pids` figures, so threads count
- What a tool starts in a unit of its own (`systemd-run`) leaves the scope and is not counted
- For a read-only session the child is bwrap and Pi runs below it in the same group; when a signal kills the child, the rest of the group is killed, else that Pi would go on writing the session
- The process can exit before its stdout is read to the end, so the exit waits for stdout, at most 500 ms, as a grandchild may keep it open
- Closing ends stdin first, then sends SIGTERM and SIGKILL to the group, each only when the process still runs one second later
- Requests have no timeout of their own; only an answer or the exit settles them
- A command that cannot be started shows as an exit (null code, or `systemd-run`'s failure code inside a scope), not as a thrown error
- Pi's stderr goes to the service's own stderr
- Only `ESRCH` counts as an already gone process group and only `ENOENT` as an already gone control group; any other failure is logged, not thrown, so the exit loop reaches every control group

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](wire/protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](service/liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRecord`](#interface-PiRecord) | type | ×9 | ×26 | An event, or a command and its response. | `packages/harness-bridge/src/pi/piProcess.ts:14` |
| [`PiProcess`](#interface-PiProcess) | class | ×2 | ×5 |  | `packages/harness-bridge/src/pi/piProcess.ts:64-226` |
| [`PiRefusal`](#interface-PiRefusal) | class | ×1 | ×1 | Pi answered a command with a refusal: it definitely did not carry it out. | `packages/harness-bridge/src/pi/piProcess.ts:28` |
| [`signalProcessGroup`](#interface-signalProcessGroup) | function | ×1 | ×2 | A group already gone is ignored; any other failure is only logged. | `packages/harness-bridge/src/pi/piProcess.ts:229-236` |

<a id="interface-PiRecord"></a>

**`PiRecord`** · `packages/harness-bridge/src/pi/piProcess.ts:14` · type · ×9 files · ×26 uses

```ts
export type PiRecord
```

An event, or a command and its response.

<a id="interface-PiProcess"></a>

**`PiProcess`** · `packages/harness-bridge/src/pi/piProcess.ts:64-226` · class · ×2 files · ×5 uses

```ts
export class PiProcess
```

<a id="interface-PiRefusal"></a>

**`PiRefusal`** · `packages/harness-bridge/src/pi/piProcess.ts:28` · class · ×1 files · ×1 uses

```ts
export class PiRefusal extends Error
```

Pi answered a command with a refusal: it definitely did not carry it out.

<a id="interface-signalProcessGroup"></a>

**`signalProcessGroup`** · `packages/harness-bridge/src/pi/piProcess.ts:229-236` · function · ×1 files · ×2 uses

```ts
export function signalProcessGroup(pid: number, signal: NodeJS.Signals): void
```

A group already gone is ignored; any other failure is only logged.
