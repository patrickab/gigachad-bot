# `packages/agent-factory/src/scenarios`

Test support for running the whole agent factory end to end with real git and Pi, and only the language model faked.

Scenario tests exercise the real background processes and the real Pi (the coding agent program) with the factory plugin, so they cover how the parts work together. A local server stands in for the model and answers each request from the test's script, as coder or reviewer. Every case gets a temporary home, settings and repository; afterwards the processes it started are stopped, wave runners before task runners, and the environment is restored. A real `pi` must be on the user's PATH.

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`scenario-kit.ts`](scenarios/scenario-kit.ts.md) | Test kit that runs the whole factory end to end in a temporary folder, with only the language model faked. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
