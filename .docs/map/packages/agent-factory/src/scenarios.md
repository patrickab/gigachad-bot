# `packages/agent-factory/src/scenarios`

Test support for running the whole agent factory end to end with real git and Pi, and the language model faked.

Scenario tests run the real background processes and the real Pi (the coding agent program) with the factory plugin, so they cover how the parts work together. A local server stands in for the model and answers requests from the test's script, as coder, reviewer or wave orchestrator; a request that ends on a tool result does not reach the script and gets a fixed answer unless the test's setup gives another, which it cannot for the result of the reviewer's verdict. When the script of a coder or orchestrator hands over nothing and the factory asks for it, the server answers that itself, for a coder with a hand-over that leaves a point open, and it completes a scripted verdict so that it settles every earlier finding its review was given. A scenario's agents run as threads of an engine and tool server of the case's own. Each case gets a temporary home, settings and repository; afterwards what it started is stopped, wave runners before task runners because they would start new tasks, and the process environment is restored. A real `pi` must be on the user's PATH, and scenarios of one file cannot run concurrently, because a case changes the environment of the whole process.

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`scenario-kit.ts`](scenarios/scenario-kit.ts.md) | Test kit that runs the whole factory end to end in a temporary folder, with the language model faked. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/harness-bridge/src/pi/`](../../harness-bridge/src/pi.md)
