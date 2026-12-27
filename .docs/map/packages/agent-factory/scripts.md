# `packages/agent-factory/scripts`

Developer commands of the agent factory: sample answers, costs, measurements, a trial with real models, moving data.

One regenerates the published sample answers of the factory, so that apps reading its JSON can test against real output and a changed answer is noticed. Another reports how much text each agent role's tool definitions take up. One measures what following the factory's work costs a supervisor (the session that started it) and a session without factory work, or what a factory with a single running task costs per minute, on a generated store that is the same for each release, so that two releases can be compared; another measures what following one agent thread costs per new transcript entry, by the length of its transcript, with the language model faked. One runs a small plan with real models, its agents as threads of the Pi engine, and prints for each check whether it passed, with success, speed, machine use and cost per role; smaller probes of it try single behaviours of thread agents without a whole plan. Two scripts move data once: the promotion of a release runs the one that moves the start commands of old task records into files of their own, so that listing tasks reads less, and a person runs the one that turns old agent feedback in the brainstorms into reported findings, which has a dry run.

## Boundaries

- `tool-sizes.ts` works in a temporary home and sets the home variables before importing any factory module; it leaves the memory store's location as it is
- `measure-looks.ts` works in a temporary home, memory store included, and calls only what the oldest release it measures exports too; its idle measurement needs a release whose agents are engine threads
- `measure-follow.ts` works in a temporary directory, agent dir and memory store included, set before the factory's modules load
- `compare-ways.ts` works in agent dirs, memory stores and clones of its own: it only reads the user's agent dir, and ends only processes of its own root
- A `.ts` script here named `migrate-`, `remove-`, `drop-` or `backfill-` is run once, automatically, when a release that adds it is promoted over an earlier one

## Where to change

- Publish a sample for a new factory answer: `packages/agent-factory/scripts/answer-samples.ts`
- Include a new agent role in the tool size report: `packages/agent-factory/scripts/tool-sizes.ts`
- Change the size or activity of the store on which releases are compared: `packages/agent-factory/scripts/measure-looks.ts`
- Change how the cost of following a long agent thread is measured: `packages/agent-factory/scripts/measure-follow.ts`
- Change the work, checks or figures of the trial run with real models: `packages/agent-factory/scripts/compare-ways.ts`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`answer-samples.ts`](scripts/answer-samples.ts.md)           | Regenerates the published sample answers of the factory and the record of their shapes. |
| [`compare-ways.ts`](scripts/compare-ways.ts.md)               | Trial script that runs one plan with its agents as engine threads on real models and checks how they did. |
| [`import-feedback.ts`](scripts/import-feedback.ts.md)         | One-time import: turns the brainstorm `feedback` records under the memory-store root (`MEMORY_STORE_ROOT`) into… |
| [`measure-follow.ts`](scripts/measure-follow.ts.md)           | Measures what following an engine thread costs per new transcript entry, by the length of the stored transcript. Run:… |
| [`measure-looks.ts`](scripts/measure-looks.ts.md)             | Measures what a supervisor costs with the factory at a given root: builds a store of the size of a real one, runs that… |
| [`migrate-task-starts.ts`](scripts/migrate-task-starts.ts.md) | One-time script that moves the start commands of old task records into files of their own. |
| [`tool-sizes.ts`](scripts/tool-sizes.ts.md)                   | Prints how much text each agent role's tool definitions take up, as a markdown report. |

## Entry points

- [`packages/agent-factory/scripts/answer-samples.ts`](scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/tool-sizes.ts`](scripts/tool-sizes.ts.md) — Command that reports the size of the tool definitions per agent role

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
- [`packages/harness-bridge/src/`](../harness-bridge/src.md)
- [`packages/harness-bridge/src/pi/`](../harness-bridge/src/pi.md)
- [`packages/harness-bridge/src/pi/wire/`](../harness-bridge/src/pi/wire.md)
