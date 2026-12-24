# `packages/agent-factory/scripts`

Developer commands of the agent factory: run its affected tests, regenerate sample answers and measure tool sizes.

The test command also runs as a gate, a check a change must pass before it merges. Two others produce sample answers of the factory, so that apps reading its JSON can test against real output and a changed answer is noticed.

## Boundaries

- Scripts that fill a temporary home set the home variables before importing any factory module, so they never touch the real factory
- A script here named `migrate-`, `remove-`, `drop-` or `backfill-` is run once, automatically, when a release that adds it is promoted

## Where to change

- Publish a sample for a new factory answer: `packages/agent-factory/scripts/answer-samples.ts`
- Change which tests the factory's gate runs, or how many at once: `packages/agent-factory/scripts/changed-tests.ts`
- Include a new agent role in the tool size report: `packages/agent-factory/scripts/tool-sizes.ts`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`answer-samples.ts`](scripts/answer-samples.ts.md)       | Regenerates the published sample answers of the factory and the record of their shapes. |
| [`changed-tests.ts`](scripts/changed-tests.ts.md)         | The factory package's test check: runs only the test files a change can affect, several at once. |
| [`tool-sizes.ts`](scripts/tool-sizes.ts.md)               | Prints how much text each agent role's tool definitions take up, as a markdown report. |
| [`waves-list-sample.ts`](scripts/waves-list-sample.ts.md) | Prints a realistic sample of the factory's progress listing as JSON, for the tests of apps that display it. |

## Entry points

- [`packages/agent-factory/scripts/answer-samples.ts`](scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/changed-tests.ts`](scripts/changed-tests.ts.md) — Command that runs the factory package's tests, for gates and by hand
- [`packages/agent-factory/scripts/tool-sizes.ts`](scripts/tool-sizes.ts.md) — Command that reports the size of the tool definitions per agent role
- [`packages/agent-factory/scripts/waves-list-sample.ts`](scripts/waves-list-sample.ts.md) — Command that prints a sample waves listing for other repositories' tests

## Imports from

- [`packages/agent-factory/src/`](src.md)
- [`packages/agent-factory/src/actions/`](src/actions.md)
- [`packages/agent-factory/src/agents/`](src/agents.md)
- [`packages/agent-factory/src/base/`](src/base.md)
- [`packages/agent-factory/src/pi/`](src/pi.md)
- [`packages/agent-factory/src/plan/`](src/plan.md)
- [`packages/agent-factory/src/task/`](src/task.md)
- [`packages/agent-factory/src/views/`](src/views.md)
- [`packages/agent-factory/src/wave/`](src/wave.md)
