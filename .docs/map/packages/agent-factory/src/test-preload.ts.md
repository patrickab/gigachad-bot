# `packages/agent-factory/src/test-preload.ts`

Test setup loaded before every test file, keeping tests away from the machine's real factory, memory and systemd.

Factory tests start real runner processes. Without this setup they would open real systemd scopes and could list or stop the tasks and waves of the factory in use on the same machine.

Consumes:
- The test runner's preload setting in `bunfig.toml`

Provides:
- A stand-in `systemd-run`, first on PATH, that runs the wrapped command directly
- An agent folder and a memory-store root of their own as every test's default
- An environment without factory role variables, even when an agent's session starts the tests
- A default test timeout of 30 seconds, which a test's own timeout overrides

Invariants:
- A new environment variable that hands a process its factory role must match the patterns here, or tests started by an agent inherit it

State:
- One temporary folder per test process, removed when it exits

Facts:
- The stand-in drops every argument up to `--`, so a `systemd-run` call without `--` runs nothing
- The long timeout is deliberate: on a loaded machine a 2-second test passes 5 seconds, and a timed-out body runs on into the next test of its file

## Directory

- [`packages/agent-factory/src/`](../src.md)
