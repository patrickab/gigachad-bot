# `packages/agent-factory/src/wave/stand-in-runners-test-kit.ts`

Test helper that replaces the factory's background wave and task processes with cheap shell loops that do no work.

Starting a real runner (the detached process that drives a wave or a task) loads the whole factory, which is wasted when a test only checks what a start records or which release it runs from. The factory's own code still starts, locks, finds and stops the stand-ins as it would real runners. Tests that need the runner's work done use the in-process kit in the workspace directory instead.

Consumes:
- The factory spawning its runners through `systemd-run <options> -- bun <entry> <arguments>`: a fake `systemd-run` first on PATH intercepts them
- The order of the task runner's arguments: task id, session dir, session id, inbox, role, message
- The entry paths `src/wave/wave-runner.ts` and `src/task/runner.ts`, by which a runner is recognized

Provides:
- A live process with the arguments of a real runner, which stays until it is stopped or the test's factory home is gone
- For a started task: a session file with its task entry, when the message is a start, and the state `running`
- For a started wave: its poke marker is taken, but none of its tasks start; the test starts them itself

Invariants:
- The test's factory home is set before the install call: the folder of the stand-ins and the poke marker's path are fixed then

State:
- A `stand-ins-*` folder in the test's factory home holds the scripts; the loops end when it is removed
- The test process's `PATH`, and `XDG_RUNTIME_DIR` when it was unset, are changed and not restored by the kit

Facts:
- It fakes `systemd-run` and not `bun` because a process has no command line for a moment while it execs, and the runner lock then takes it for ended; the spawn code waits that out for `systemd-run` alone
- `XDG_RUNTIME_DIR` is set because the spawn code uses `systemd-run` only with it
- A runner keeps the PATH it was started with, so a later install call affects only what starts after it
- Commands other than the chosen runner entries run for real through the fake `systemd-run`

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`installStandInRunners`](#interface-installStandInRunners) | function | ×0 | ×0 | From now on the `runners` this process starts are stand-ins, the others the real ones (`[]`: all real). | `packages/agent-factory/src/wave/stand-in-runners-test-kit.ts:39-64` |

<a id="interface-installStandInRunners"></a>

**`installStandInRunners`** · `packages/agent-factory/src/wave/stand-in-runners-test-kit.ts:39-64` · function · ×0 files · ×0 uses

```ts
export function installStandInRunners(runners: StandInRunner[] = ["wave", "task"]): void
```

From now on the `runners` this process starts are stand-ins, the others the real ones (`[]`: all real).
