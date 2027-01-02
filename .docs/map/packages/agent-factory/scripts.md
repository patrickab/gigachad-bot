# `packages/agent-factory/scripts`

Developer commands of the agent factory: sample answers, generated types and answer checks, and work measurements.

One regenerates the published sample answers and sample notices of the factory, the samples of the exports for programs (figures, review findings and review texts) also as JSON files for readers outside TypeScript, so that apps reading the factory's output can test against real output and a changed answer is noticed. Two write what would otherwise be written twice by hand, and `scripts/sync-factory-answers.sh` at the repository's root runs both: one generates, from the schemas of answer shapes and of what agents hand over, the backend's Python models of what the factory and genai-host answer and the factory's published TypeScript types; the other generates, from the list of answers the gigachad frontend reads, the tables by which the frontend checks them. One measures what following the factory's work costs a supervisor (the session that started it) and a session without factory work, or what a factory with a single running task costs per minute, on a generated store that is the same for each release, so that two releases can be compared. One prints quality figures of the factory's work in a time window, such as how often a first review rejects, rounds and cost per task, and how agents handed over their results, each with the number of cases it rests on and unknown where the stored data cannot tell.

## Boundaries

- `measure-looks.ts` works in a temporary home, memory store included, and calls only what the oldest release it measures exports too; its idle measurement needs a release whose agents are engine threads
- `generate-answer-tables.ts` reads the gigachad frontend's answer types under `src/frontend/`
- A `.ts` script here named `migrate-`, `remove-`, `drop-` or `backfill-` is run once, automatically, when a release that adds it is promoted over an earlier one (src/release.ts)

## Where to change

- Publish a sample for a new factory answer or notice: `packages/agent-factory/scripts/answer-samples.ts`
- Generate models from a new schema source, or support a new kind of schema: `packages/agent-factory/scripts/generate-models.ts`
- Let the frontend check a kind of type the table generator cannot express: `packages/agent-factory/scripts/generate-answer-tables.ts`
- Change the size or activity of the store on which releases are compared: `packages/agent-factory/scripts/measure-looks.ts`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`answer-samples.ts`](scripts/answer-samples.ts.md)                 | Regenerates the published sample answers and notices of the factory and the record of the answers' shapes. |
| [`generate-answer-tables.ts`](scripts/generate-answer-tables.ts.md) | Generates the tables by which the frontend checks the factory's answers, from the `FactoryAnswers` interface of… |
| [`generate-models.ts`](scripts/generate-models.ts.md)               | Generates Python models and published TypeScript types from the schemas of agent and service answers. |
| [`measure-looks.ts`](scripts/measure-looks.ts.md)                   | Benchmark of what a supervising session costs with a factory of real size, or with one running task when idle. |
| [`quality-baseline.ts`](scripts/quality-baseline.ts.md)             | Command that prints the factory's quality figures for a time window: releases, rejections, rounds, cost, hand-overs. |

## Entry points

- [`packages/agent-factory/scripts/answer-samples.ts`](scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/generate-models.ts`](scripts/generate-models.ts.md) — Run by `scripts/sync-factory-answers.sh`, or with `--check` to find stale generated files
- [`packages/agent-factory/scripts/quality-baseline.ts`](scripts/quality-baseline.ts.md) — Run by hand: `bun scripts/quality-baseline.ts --from <ISO time> --to <ISO time>`

## Imports from

- [`packages/agent-factory/src/`](src.md)
- [`packages/agent-factory/src/actions/`](src/actions.md)
- [`packages/agent-factory/src/agents/`](src/agents.md)
- [`packages/agent-factory/src/base/`](src/base.md)
- [`packages/agent-factory/src/stats/`](src/stats.md)
- [`packages/agent-factory/src/task/`](src/task.md)
- [`packages/agent-factory/src/views/`](src/views.md)
- [`packages/agent-factory/src/wave/`](src/wave.md)
- [`packages/harness-bridge/src/`](../harness-bridge/src.md)
- [`packages/harness-bridge/src/pi/wire/`](../harness-bridge/src/pi/wire.md)
