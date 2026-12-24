# `packages/agent-factory/src/test-preload.ts`

Test setup loaded before every test file: keeps tests off the machine's real factory and ends what they leave behind.

Factory tests start real runner processes. Without this setup they would open real systemd scopes, could list or stop the tasks and waves of the factory in use on the same machine, and would leave detached processes running for good.

Consumes:
- The test runner's preload setting in `bunfig.toml`
- Linux's /proc, through which leftover processes are found by their environment

Provides:
- A stand-in `systemd-run`, first on PATH, that runs the wrapped command directly
- An agent folder and a memory-store root of their own as every test's default
- An environment without factory role variables, even when an agent's session starts the tests
- A default test timeout of 30 seconds, which a test's own timeout overrides
- A watcher that ends the processes the run started and left, also when the run itself was killed

Invariants:
- A new environment variable that hands a process its factory role must match the patterns here, or tests started by an agent inherit it
- A process a test starts must keep `FACTORY_TEST_RUN` in its environment, or it is not found and ended after the run

State:
- One temporary folder per preload under the OS temp dir
- A detached watcher process per test process, which outlives it until the leftovers are ended

Facts:
- The temporary folder stays behind also after a passing run: under `bun test` 1.4.5 the `exit` handler that should remove it leaves it
- The watcher ends processes only and removes no folder
- The watcher runs outside the test run's process group, so that killing the run does not kill it too
- The stand-in drops every argument up to `--`, so a `systemd-run` call without `--` runs nothing
- The long timeout is deliberate: on a loaded machine a 2-second test passes 5 seconds, and a timed-out body runs on into the next test of its file

## Directory

- [`packages/agent-factory/src/`](../src.md)
