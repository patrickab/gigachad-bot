# `packages/agent-factory/scripts`

Developer commands of the agent factory: regenerate its sample answers and measure the size of its agents' tools.

One regenerates the published sample answers of the factory, so that apps reading its JSON can test against real output and a changed answer is noticed. The other reports how much text each agent role's tool definitions take up.

## Boundaries

- `tool-sizes.ts` works in a temporary home and sets the home variables before importing any factory module; it leaves the memory store's location as it is
- A `.ts` script here named `migrate-`, `remove-`, `drop-` or `backfill-` is run once, automatically, when a release that adds it is promoted over an earlier one

## Where to change

- Publish a sample for a new factory answer: `packages/agent-factory/scripts/answer-samples.ts`
- Include a new agent role in the tool size report: `packages/agent-factory/scripts/tool-sizes.ts`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`answer-samples.ts`](scripts/answer-samples.ts.md) | Regenerates the published sample answers of the factory and the record of their shapes. |
| [`tool-sizes.ts`](scripts/tool-sizes.ts.md)         | Prints how much text each agent role's tool definitions take up, as a markdown report. |

## Entry points

- [`packages/agent-factory/scripts/answer-samples.ts`](scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/tool-sizes.ts`](scripts/tool-sizes.ts.md) — Command that reports the size of the tool definitions per agent role

## Imports from

- [`packages/agent-factory/src/actions/`](src/actions.md)
- [`packages/agent-factory/src/agents/`](src/agents.md)
- [`packages/agent-factory/src/pi/`](src/pi.md)
- [`packages/agent-factory/src/views/`](src/views.md)
