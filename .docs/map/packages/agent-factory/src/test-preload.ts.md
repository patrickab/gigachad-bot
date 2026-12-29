# `packages/agent-factory/src/test-preload.ts`

Test setup loaded before every test file of the factory: keeps tests off the machine's real factory

Factory tests start real runner processes. Without this setup they would open real systemd scopes, could list or stop the tasks and waves of the factory in use on the same machine, and would depend on the developer's machine settings and model quota. It also makes those processes cheap to start, by putting off the load of large libraries until something calls them.

Consumes:
- The test runner's preload setting in `bunfig.toml`
- `machine-settings/test-run-folder`: the run's own temp folder and the end of what the run left behind
- The preload in `pi/`, which loads Pi's library and a few others at the first call of one of their functions
- The user's Pi cache of compiled plugin files, `/tmp/jiti`

Provides:
- A stand-in `systemd-run`, first on PATH, that runs the wrapped command directly
- An agent folder and a memory-store root of their own, in the run's temp folder, as every test's default
- No machine settings file and no genai-host token: both variables name files in the run's temp folder that the preload does not create
- An environment without factory role variables, even when an agent's session starts the tests
- The same core-budget environment run alone or inside a booked command: `FACTORY_SLOT_HELD=1` and no `FACTORY_TEST_JOBS`
- No machine sampler beside the runners a test starts (`FACTORY_MACHINE_SAMPLER=off`)
- A 300 ms wait for an engine service that may be starting (`FACTORY_ENGINE_WAIT_MS`), so tests start theirs before they connect
- No automatic git maintenance in any repository a test uses
- The late load of libraries in the test process and, through `BUN_OPTIONS`, in every bun process a test starts
- The user's cache of transpiled files for those processes, because a test's own `HOME` starts with an empty one
- The user's cache of compiled Pi plugin files, linked as `jiti` into the run's temp folder
- A default test timeout of 30 seconds, which a test's own timeout overrides

Invariants:
- A new environment variable that hands a process its factory role must match the patterns here, or tests started by an agent inherit it
- A test that needs a real booking must delete `FACTORY_SLOT_HELD` in its environment
- What it imports must lie in the factory release's paths: a promotion runs the scenarios in the release tree

Facts:
- `/tmp/jiti` is shared and stays after a run on purpose: with an empty cache the first Pi of every test file compiles the plugin files again
- A runner a test starts inherits no booking: its gates book cores in the factory home of that test
- The preload in `BUN_OPTIONS` is written with `=`: as two arguments, bun takes the word `test` after it for the package script and starts itself for ever
- The stand-in drops every argument up to `--`, so a `systemd-run` call without `--` runs nothing
- The long timeout is deliberate: on a loaded machine a 2-second test passes 5 seconds, and a timed-out body runs on into the next test of its file
- A test that needs a machine size writes its own machine file (`setMachine` of `task/core-test-kit.ts`)

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/pi/test-preload.ts`](pi/test-preload.ts.md)
