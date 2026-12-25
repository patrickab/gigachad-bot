# `packages/agent-factory/scripts`

Developer commands of the agent factory: regenerate its sample answers and measure the size of its agents' tools.

Two of them produce sample answers of the factory, so that apps reading its JSON can test against real output and a changed answer is noticed. The third reports how much text each agent role's tool definitions take up.

## Boundaries

- Scripts that work in a temporary home set the home variables before importing any factory module; `waves-list-sample.ts` also redirects the memory store, where plans lie, while `tool-sizes.ts` leaves it as it is
- A `.ts` script here named `migrate-`, `remove-`, `drop-` or `backfill-` is run once, automatically, when a release that adds it is promoted over an earlier one

## Where to change

- Publish a sample for a new factory answer: `packages/agent-factory/scripts/answer-samples.ts`
- Include a new agent role in the tool size report: `packages/agent-factory/scripts/tool-sizes.ts`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`answer-samples.ts`](scripts/answer-samples.ts.md)       | Regenerates the published sample answers of the factory and the record of their shapes. |
| [`tool-sizes.ts`](scripts/tool-sizes.ts.md)               | Prints how much text each agent role's tool definitions take up, as a markdown report. |
| [`waves-list-sample.ts`](scripts/waves-list-sample.ts.md) | Prints a realistic sample of the factory's progress listing as JSON, for the tests of apps that display it. |

## Entry points

- [`packages/agent-factory/scripts/answer-samples.ts`](scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/tool-sizes.ts`](scripts/tool-sizes.ts.md) — Command that reports the size of the tool definitions per agent role
- [`packages/agent-factory/scripts/waves-list-sample.ts`](scripts/waves-list-sample.ts.md) — Command that prints a sample waves listing for other repositories' tests

## Imports from

- [`packages/agent-factory/src/`](src.md)
- [`packages/agent-factory/src/actions/`](src/actions.md)
- [`packages/agent-factory/src/agents/`](src/agents.md)
- [`packages/agent-factory/src/pi/`](src/pi.md)
- [`packages/agent-factory/src/plan/`](src/plan.md)
- [`packages/agent-factory/src/task/`](src/task.md)
- [`packages/agent-factory/src/views/`](src/views.md)
- [`packages/agent-factory/src/wave/`](src/wave.md)
