# `packages/agent-factory/src/test-preload.ts`

Test setup loaded before every test file: keeps tests off the machine's real factory and removes what they leave behind.

Factory tests start real runner processes. Without this setup they would open real systemd scopes, could list or stop the tasks and waves of the factory in use on the same machine, and would leave detached processes and temporary folders behind for good. It also makes those processes cheap to start, by putting off the load of large libraries until something calls them.

Consumes:
- The test runner's preload setting in `bunfig.toml`
- Linux's /proc, through which leftover processes are found by their environment, and a `tail` that knows `--pid`
- The preload in `pi/`, which loads Pi's library and a few others at the first call of one of their functions

Provides:
- A stand-in `systemd-run`, first on PATH, that runs the wrapped command directly
- A folder of the run's own as `TMPDIR`, holding everything a test creates in the temp dir
- An agent folder and a memory-store root of their own as every test's default
- An environment without factory role variables, even when an agent's session starts the tests
- The same core-budget environment run alone or inside a booked command: `FACTORY_SLOT_HELD=1` and no `FACTORY_TEST_JOBS`, so code in the test process books, waits for and measures nothing
- No machine sampler beside the runners a test starts (`FACTORY_MACHINE_SAMPLER=off`)
- No automatic git maintenance in any repository a test uses, set through git's `GIT_CONFIG_COUNT` variables
- The late load of libraries in the test process and, through `BUN_OPTIONS`, in every bun process a test starts
- The user's cache of transpiled files for those processes, because a test's own `HOME` starts with an empty one
- A default test timeout of 30 seconds, which a test's own timeout overrides
- A watcher that ends the processes the run left and then removes its folder, also when the run was killed

Invariants:
- A new environment variable that hands a process its factory role must match the patterns here, or tests started by an agent inherit it
- A test that asserts a booking or a command fact of `runBooked` in its own process must delete `FACTORY_SLOT_HELD` in its environment and use a factory home of its own
- A process a test starts must keep `FACTORY_TEST_RUN` in its environment, or it is not found and ended after the run
- Leftover processes end before the folder is removed: a late write would bring it back
- Unix sockets in test homes must fit 108 bytes, the factory's deepest being the tool server's socket: a deeper home or a longer home name needs a lower limit on the temp dir's length

State:
- One temporary folder per preload, under the OS temp dir or, when that path is too long, under /tmp
- A detached watcher process per preload, which outlives the test process until the leftovers are gone

Facts:
- A detached runner a test starts does not inherit `FACTORY_SLOT_HELD`: its gates book cores in the factory home of that test
- The preload in `BUN_OPTIONS` is written with `=`: as two arguments, bun takes the word `test` after it for the package script and starts itself for ever
- Cleanup is the watcher's alone: `bun test` runs no `exit` handler
- The watcher runs in a subshell whose parent ends at once: a worker of `bun test --parallel` ends its descendants when it is done, and as one of them the watcher left the run's folder behind
- `Bun.spawn` without an `env` hands on the environment the process started with, not later changes to `process.env`; the preload replaces its default so that such a child carries `FACTORY_TEST_RUN`
- The folder disappears a few seconds after the run, not with it: the watcher gives leftovers two seconds to end after each signal
- The watcher runs outside the test run's process group, so that killing the run does not kill it too
- The stand-in drops every argument up to `--`, so a `systemd-run` call without `--` runs nothing
- The long timeout is deliberate: on a loaded machine a 2-second test passes 5 seconds, and a timed-out body runs on into the next test of its file

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/pi/test-preload.ts`](pi/test-preload.ts.md)
